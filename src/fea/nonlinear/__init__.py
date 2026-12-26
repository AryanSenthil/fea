"""In-house nonlinear static solver (float64): plasticity, large deformation, contact with and without friction.

A second, independent implementation next to CalculiX. It exists as a cross-check on the same mesh, as
the place where integration-point state, tangent and convergence reporting are under the platform's
control, and as the in-house path of ``nonlinear_static`` studies and of ``quasi_static`` events (``run_nonlinear_study``,
``supported``). Names load on first use, so importing the package loads neither NumPy nor SciPy.

Can do:

* elements and materials: TET10 meshes with the 4, 14, 15 or 24 point rule; small-strain J2 plasticity with
  piecewise-linear isotropic hardening; total Lagrangian St. Venant-Kirchhoff, compressible neo-Hookean and
  Hencky elasticity; finite-strain J2 in logarithmic strain space;
* loads: forces and gravity as dead loads; a pressure and a moment as dead loads on the undeformed shape, or
  with large deformation a pressure that follows the deforming surface and a moment that keeps its size and
  direction in space while its faces turn, both with their load stiffness; thermal strain from a uniform
  temperature change, from a linear temperature field and from the temperatures of a stored result (a field is
  interpolated to the integration points, where the kernels take one value each);
* supports, with reactions: the linear path's constraint map as long as it acts on one node at a time (fixed
  and prescribed displacements on faces and on edges, sliding planes along any direction, symmetry planes);
* the method: Newton-Raphson with increment cutting and a line search; arc-length continuation through limit
  loads, snap-through and buckling, with the limit and bifurcation points marked (a bifurcation only where
  the linear solver counts the negative pivots; the run lists the increments it could not check); a run under load control
  that stopped is continued from its stored result (``solver.extra["nl_restart_from"]``, ``fea.nonlinear.restart``);
* load histories: every load, temperature and prescribed displacement of a study can follow its own amplitude over an event of
  ``transient.duration`` seconds, up and down again (autofrettage, residual stress, springback), in a ``quasi_static`` study or a
  ``nonlinear_static`` one; without inertia, under load control (``fea.nonlinear.timeline``; in code ``LoadHistory``);
* bonded contact between faces that share their nodes, or tied between separate meshes (``solver.extra["nl_tie_method"]``);
* contact between separate meshes, which opens and closes, without friction or with one Coulomb coefficient per contact (it sticks through a
  stick stiffness and slides at the limit; the answer depends on the order of the loads), beside ties, load histories and restart: in a study with
  ``solver.extra["nl_contact_method"] = "stiffness"``, in code with ``plan_contacts``, ``ContactSet`` and
  ``solve_nonlinear(..., contact=...)`` (``fea.nonlinear.contact``). Small sliding: a run stops by name when a
  closed point has slid farther than a small part of an element edge, or when the loads need more friction than there is;
* where it runs: on the GPU for larger models when one is present and allowed (the element kernel, and the
  linear solves by cuDSS with a float64 factor and one symbolic analysis per run), else on the CPU (the
  threaded element kernel; SuperLU in the process for small systems, MUMPS for larger ones).

Load control (the default) stops at a limit load and reports the last converged load factor; the
arc-length continuation is asked for (``NewtonControls.arc_length``, the study's ``nonlinear.arc_length``).

Cannot do: friction that depends on pressure, speed or temperature or differs between sticking and sliding, contact that slides far, contact of a body with itself, contact with arc length, constraints that couple several nodes other than ties, arc length with a load history,
a jump in a load history, inertia and rate effects, heat conditions in the study,
kinematic hardening, creep, elements other than TET10. ``supported(study)`` says what a given study asks
for that is not there.
"""

from fea._lazy import lazy

__getattr__, __dir__, __all__ = lazy(__name__, {
    # the study adapter
    "run_nonlinear_study": "study", "supported": "study",
    # the Newton driver
    "IncrementReport": "driver", "NewtonControls": "driver", "NonlinearResult": "driver", "NonlinearState": "driver",
    "solve_nonlinear": "driver", "tangent_and_force": "driver",
    # contact with and without friction
    "ContactEvaluation": "contact", "ContactOptions": "contact", "ContactPlan": "contact", "ContactSet": "contact", "FreeMotions": "contact",
    "FrictionState": "contact", "plan_contacts": "contact",
    # load histories
    "LoadHistory": "history", "PiecewiseLinear": "history", "turning_points": "history",
    # elements, assembly, loads, linear solve
    "ElementKernel": "kernels", "element_response": "kernels", "TangentPattern": "assembly",
    "FollowerPressure": "follower", "SessionSolve": "linsolve",
    # material models
    "AUTO": "models", "HENCKY": "models", "J2_LOG": "models", "J2_SMALL": "models", "LINEAR_ELASTIC": "models",
    "MODELS": "models", "NEO_HOOKEAN": "models", "SVK": "models", "resolve_model": "models",
})
