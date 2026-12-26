"""The stiffness that a loaded part adds to itself, for the frequencies of a part under load.

The loads of a study put the part under stress, and the stress changes its stiffness: a pulled string sounds higher, a
pushed column lower. The modes of the loaded part follow from

    (K + K_g + K_p) x = omega^2 M x,

all matrices on the undeformed shape. ``K_g`` is the geometric stiffness of the static stress (``fea.fem.geometric``:
tension stiffens). ``K_p`` belongs to the pressures: a pressure that stays normal to a moving face turns its force with
the face, which adds or takes stiffness (``fea.nonlinear.follower``, whose sign, minus the derivative of the force, is
the one of a stiffness). Measured on a cantilever 0.4 x 0.04 x 0.02 m with 20 MPa on its end face: 105.157 Hz without
load, 95.651 Hz with a pressure of fixed direction, 106.592 Hz with a pressure that follows, 106.597 Hz in CalculiX.

``prestress_stiffness`` returns ``K_g + K_p`` on the unknowns of a constraint map, ``refusals`` says before any work
what cannot be done. The stability check and the modes are in ``fea.solvers.prestress``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from fea.core.errors import InputError, NotSupportedError
from fea.core.mesh import Mesh
from fea.core.study import (
    Displacement,
    EdgeDisplacement,
    NonlinearOptions,
    PressureLoad,
    StudySpec,
    StudyType,
)
from fea.fem.constraints import Constraints
from fea.fem.geometric import assemble_geometric_stiffness
from fea.fem.loads import selector_ids

#: What a pressure does when the part vibrates: it turns with the face, or it keeps its direction.
PRESSURE_MODES = ("follower", "dead")
#: Nonlinear settings whose default is true in every study, a modal one too: they say nothing about what the user wants.
_TRUE_IN_EVERY_STUDY = ("large_deformation", "plasticity")

LINEAR_STATE_NOTE = "the stress under the loads is that of a linear static solve: small displacements and elastic material"
FOLLOWER_NOTE = ("pressures follow the surface as the part vibrates (their load stiffness is included). A buckling study keeps the direction of a "
                 "pressure instead, so its load factor can differ from the load at which these frequencies reach zero")
DEAD_NOTE = "pressures keep their direction as the part vibrates (no load stiffness), as in a buckling study"


@dataclass(eq=False)
class PrestressStiffness:
    """What the static state adds to the stiffness of the unknowns."""

    #: ``K_g + K_p`` as CSR (n_free, n_free), symmetric.
    matrix: sp.csr_matrix
    #: Largest unsymmetric entry of ``K_p`` on the unknowns over its largest entry; None when no pressure stiffness was added.
    pressure_asymmetry: float | None = None
    #: What a reader of the frequencies should know, in words.
    notes: list[str] = field(default_factory=list)


def wanted(study: StudySpec) -> bool:
    """True for a modal study that asks for the frequencies of the loaded part (``modal.prestress``)."""
    return study.type == StudyType.MODAL and bool(getattr(study.modal, "prestress", False))


def nonlinear_settings(study: StudySpec) -> list[str]:
    """Settings of a nonlinear solve that the study sets to something else than their default: load increments in the main,
    since ``StudySpec`` itself refuses most of the others in a modal study."""
    return [name for name, info in NonlinearOptions.model_fields.items()
            if name not in _TRUE_IN_EVERY_STUDY and getattr(study.nonlinear, name) != info.default]


def nonlinear_state_text(names: list[str]) -> str:
    """The words of the refusal ``prestress_nonlinear_state``, for every engine."""
    return (f"the stress behind the frequencies of a loaded part comes from a linear static solve, which has no use for "
            f"{', '.join(f'nonlinear.{name}' for name in names)}")


NONLINEAR_STATE_HINT = ("remove these settings: large deformation and yielding are not part of the stress. "
                        "Run a nonlinear static study to see whether the part leaves the linear range under its loads")


def _moves_a_support(study: StudySpec) -> bool:
    return any(isinstance(s, Displacement | EdgeDisplacement) and any((s.ux, s.uy, s.uz)) for s in study.supports)


def missing_load(study: StudySpec) -> InputError | None:
    """The error of a study with nothing that could stress the part; None when there is something."""
    if study.loads or _moves_a_support(study):
        return None
    return InputError("the frequencies under load were asked for, and the study has no load and no prescribed displacement",
                      code="prestress_without_load", hint="add a load, or set modal.prestress to false for the unloaded part")


def refusals(study: StudySpec) -> list[InputError | NotSupportedError]:
    """What this study asks for that the frequencies of a loaded part cannot give, found before any work.

    Empty for a study that does not ask for them (``wanted``) and for one that can run. The caller raises the first.
    """
    if not wanted(study):
        return []
    out: list[InputError | NotSupportedError] = []
    loose = sorted({c.kind for c in study.contacts if c.kind != "bonded"})
    if loose:
        out.append(NotSupportedError(f"the frequencies of a loaded part cannot be found with a contact that can open or slide ({', '.join(loose)})",
                                     code="prestress_contact", hint="make the contact bonded, or merge the bodies into one mesh"))
    names = nonlinear_settings(study)
    if names:
        out.append(NotSupportedError(nonlinear_state_text(names), code="prestress_nonlinear_state", hint=NONLINEAR_STATE_HINT))
    missing = missing_load(study)
    if missing is not None:
        out.append(missing)
    return out


def _pressure_stiffness(mesh: Mesh, loads: list[tuple[list[int], float]], constraints: Constraints) -> tuple[sp.csr_matrix, float]:
    """Symmetric part of the load stiffness on the unknowns, and its relative asymmetry."""
    from fea.nonlinear.assembly import TangentPattern  # here, so that fea.fem does not load fea.nonlinear
    from fea.nonlinear.follower import FollowerPressure

    pattern = TangentPattern(mesh.tets, mesh.n_nodes)
    full = FollowerPressure(mesh, loads, pattern, stiffness="full").stiffness_matrix(np.zeros(mesh.n_dof), pattern)
    reduced = sp.csr_matrix(constraints.reduce_matrix(full, symmetric=False))
    largest = float(np.abs(reduced.data).max()) if reduced.nnz else 0.0
    skew = (reduced - reduced.T).tocsr()
    unsymmetric = 0.5 * float(np.abs(skew.data).max()) if skew.nnz else 0.0
    return ((reduced + reduced.T) * 0.5).tocsr(), unsymmetric / largest if largest > 0.0 else 0.0


def prestress_stiffness(mesh: Mesh, study: StudySpec, materials, constraints: Constraints, stress_ip: np.ndarray, *,
                        rule_points: int, pressure: str = "follower") -> PrestressStiffness:
    """``K_g + K_p`` of the static state, reduced to the unknowns of ``constraints``.

    ``stress_ip`` is the stress of the static solve at the points of ``tet_rule(rule_points)``, thermal part taken off.
    ``constraints`` is the map of that solve; the prescribed displacements in it do not enter, since the part vibrates
    about the state they made. ``materials`` is not read: the stress already holds what they did. ``pressure`` is one
    of ``PRESSURE_MODES``. Loads count in full, whatever amplitude they name.

    ``K_p`` is symmetric on the unknowns when the rim of the loaded surface is held. When the rim is free it is not, and
    a true answer would need complex modes; its symmetric part is used then, as CalculiX does, and a note says so.
    """
    from fea.nonlinear.follower import SYMMETRY_TOL

    if pressure not in PRESSURE_MODES:
        raise InputError(f"unknown pressure mode '{pressure}'", hint=f"choices: {', '.join(PRESSURE_MODES)}")
    matrix = constraints.reduce_matrix(assemble_geometric_stiffness(mesh, stress_ip, rule_points=rule_points))
    notes = [LINEAR_STATE_NOTE]
    named = sorted({item.amplitude for item in (*study.loads, *study.supports) if getattr(item, "amplitude", None)})
    if named:
        notes.append(f"amplitude(s) {', '.join(named)} are not used: the full value of the loads makes the stress")
    loads = [(selector_ids(load.faces, f"load {k} (pressure)"), float(load.magnitude))
             for k, load in enumerate(study.loads) if isinstance(load, PressureLoad) and load.magnitude != 0.0]
    asymmetry = None
    if loads and pressure == "dead":
        notes.append(DEAD_NOTE)
    elif loads:
        K_p, asymmetry = _pressure_stiffness(mesh, loads, constraints)
        matrix = matrix + K_p
        notes.append(FOLLOWER_NOTE)
        if asymmetry > SYMMETRY_TOL:
            notes.append(f"warning: the rim of a face under pressure is free to move, so the load stiffness is not symmetric (by {asymmetry:.2g} of its "
                         "largest entry). Its symmetric part was used, as CalculiX does: a pressure that follows such a face can also feed "
                         "energy into the motion (flutter), which these frequencies do not show")
    matrix = sp.csr_matrix(matrix)
    matrix.sort_indices()
    return PrestressStiffness(matrix, asymmetry, notes)
