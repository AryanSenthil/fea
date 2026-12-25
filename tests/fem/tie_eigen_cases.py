"""The modal and the buckling chain across a tie, call by call as ``fea.studies.inhouse_structural`` makes them.

The one difference is the call that builds the constraints: ``build_tied_constraints`` in the place of
``build_constraints``. Assembly, solver options, factor precision, the reuse of the static factorization and the check
of the rigid-body modes are the product's own, imported from ``fea.studies``: a change of those names there shows here.
This file holds no tests.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import tie_cases as tc

from fea.core.mesh import Mesh
from fea.core.study import Fixed, PressureLoad, StudySpec
from fea.core.testing import box_mesh
from fea.fem.recovery import strain_stress_ip
from fea.fem.ties import build_tied_constraints
from fea.solvers import eigen
from fea.studies.gates import eigen_gates
from fea.studies.inhouse import Run, StudySolver, assemble, eigen_precision, load_vector
from fea.studies.inhouse_structural import EIGEN_TOLERANCE

#: Faces of ``tied_column`` (numbered as in ``tc.two_blocks``): the lower end and the upper end.
BASE, TOP = 5, 12


# ------------------------------------------------------------------------------------------------ meshes
def tied_column(thickness: float, half: float, lower, upper) -> Mesh:
    """A square bar along z in two halves of length ``half`` with separate nodes, tied at mid-length (face 6 under face 11).

    ``lower`` and ``upper`` are the divisions of each half along x, y and z.
    """
    low = box_mesh((thickness, thickness, half), lower, body=1)
    up = box_mesh((thickness, thickness, half), upper, origin=(0.0, 0.0, half), body=2)
    return tc.merge_meshes([low, tc.shift_faces(up, 6)])


def volume(mesh: Mesh) -> float:
    """Volume of a mesh with straight edges, from the corners of its tetrahedra."""
    x = mesh.nodes[mesh.tets[:, :4]]
    return math.fsum(np.abs(np.linalg.det(x[:, 1:] - x[:, :1])) / 6.0)


# --------------------------------------------------------------------------------------------- the chains
def make_run(mesh: Mesh, study: StudySpec) -> Run:
    """What the study layer hands to its runners: mesh, study and the material of each body."""
    return Run(mesh, study, {int(body): item.material for item in study.materials for body in item.bodies.ids})


def modal_study(n_modes: int, *, supports=(), contacts=None, extra=None) -> StudySpec:
    """A modal study of the pair with the joint as a bonded contact; ``contacts=[]`` for a mesh that is one already."""
    study = tc.tie_study(contacts, study_type="modal", supports=list(supports), extra=extra)
    study.modal.n_modes = n_modes
    return study


def solve_modal(mesh: Mesh, study: StudySpec, *, tol: float = EIGEN_TOLERANCE) -> SimpleNamespace:
    """What ``run_modal`` computes, up to its check of the rigid-body modes (``gate``)."""
    run, options = make_run(mesh, study), study.modal
    constraints = build_tied_constraints(mesh, study)
    K, M = assemble(run, "stiffness"), assemble(run, "mass")
    run.release_gpu()
    K_ff, M_ff = constraints.reduce_matrix(K), constraints.reduce_matrix(M)
    solver = StudySolver(run, precision=eigen_precision(run))
    try:
        result = eigen.modal(K_ff, M_ff, options.n_modes, solver=solver, tol=tol, directions=None)
    finally:
        solver.close()
    found = int(np.count_nonzero(result.rigid))
    expected = min(int(constraints.rigid_body_modes), options.n_modes)
    checks = eigen_gates(result.residuals, rigid_modes_found=found, rigid_modes_expected=expected, kind="modal")
    return SimpleNamespace(
        constraints=constraints, K=K, M=M, K_ff=K_ff, M_ff=M_ff, result=result, found=found, checks=checks,
        gate={check.name: check.status for check in checks}, energy=result.stats["energy_ratio"],
        shapes=constraints.expand(result.vectors, homogeneous=True),
    )


def column_study(study_type: str, *, contacts=None, pressure: float = 1e6, n_modes: int = 3, extra=None) -> StudySpec:
    """``tied_column`` clamped at the lower end; for buckling with a pressure on the upper end."""
    loads = [PressureLoad(faces=tc.faces(TOP), magnitude=pressure)] if study_type == "buckling" else []
    study = tc.tie_study(contacts, study_type=study_type, supports=[Fixed(faces=tc.faces(BASE))], loads=loads, extra=extra)
    getattr(study, study_type).n_modes = n_modes
    return study


def solve_buckling(mesh: Mesh, study: StudySpec, *, tol: float = EIGEN_TOLERANCE) -> SimpleNamespace:
    """What ``run_buckling`` computes: the static solve, the geometric stiffness of its stress, the load factors.

    ``records`` is what ``StudySolver`` notes of its factorizations, one entry for each; ``static_solves`` is the number of
    solves with the first one before the eigen solve began.
    """
    run = make_run(mesh, study)
    constraints = build_tied_constraints(mesh, study)
    K, load = assemble(run, "stiffness"), load_vector(run, mesh, study, run.materials)
    K_ff, f_f = constraints.reduce(K, load)
    solver = StudySolver(run, precision=eigen_precision(run))
    try:
        factor = solver.factorize(K_ff)
        u = constraints.expand(factor.solve(f_f))
        static_solves = solver.records[0]["n_solves"]
        _, stress_ip = strain_stress_ip(mesh, run.materials, u, rule_points=run.rule["geometric"])
        K_g = assemble(run, "geometric", stress_ip=stress_ip)
        run.release_gpu()
        Kg_ff = constraints.reduce_matrix(K_g)
        result = eigen.buckling(K_ff, Kg_ff, study.buckling.n_modes, factorization=factor, tol=tol)
    finally:
        solver.close()
    return SimpleNamespace(
        constraints=constraints, K=K, K_ff=K_ff, K_g=K_g, Kg_ff=Kg_ff, load=load, u=u, stress_ip=stress_ip, result=result,
        factor=factor, records=solver.records, static_solves=static_solves,
        gate={check.name: check.status for check in eigen_gates(result.residuals, kind="buckling")},
    )
