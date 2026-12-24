"""In-house nonlinear static solver (float64): plasticity and large deformation, no contact.

A second, independent implementation next to CalculiX. It exists as a cross-check on the same mesh, as
the place where integration-point state, tangent and convergence reporting are under the platform's
control, and as the in-house path of ``nonlinear_static`` studies (``run_nonlinear_study``,
``supported``). Names load on first use, so importing the package loads neither NumPy nor SciPy.

Can do: TET10 meshes; small-strain J2 plasticity with piecewise-linear isotropic hardening; total
Lagrangian St. Venant-Kirchhoff, compressible neo-Hookean and Hencky elasticity; finite-strain J2 in
logarithmic strain space; dead loads; prescribed displacements; supports as the linear path's
constraint map (sliding planes along any direction, symmetry planes), with reactions; a pressure that
follows the deforming surface, with its load stiffness; thermal strain from a temperature change;
Newton-Raphson with increment cutting and a line search; arc-length continuation through limit loads,
snap-through and buckling, with the limit and bifurcation points marked; the linear solves on the GPU
(cuDSS, float64, one symbolic analysis per run) when one is present and allowed, else on the CPU chain.

Load control (the default) stops at a limit load and reports the last converged load factor; the
arc-length continuation is asked for (``NewtonControls.arc_length``, the study's ``nonlinear.arc_length``).

Cannot do: contact, constraints that couple several nodes, kinematic hardening, creep, temperature
fields that vary in space, elements other than TET10.
"""

from fea._lazy import lazy

__getattr__, __dir__, __all__ = lazy(__name__, {
    # the study adapter
    "run_nonlinear_study": "study", "supported": "study",
    # the Newton driver
    "IncrementReport": "driver", "NewtonControls": "driver", "NonlinearResult": "driver", "NonlinearState": "driver",
    "solve_nonlinear": "driver", "tangent_and_force": "driver",
    # elements, assembly, loads, linear solve
    "ElementKernel": "kernels", "element_response": "kernels", "TangentPattern": "assembly",
    "FollowerPressure": "follower", "SessionSolve": "linsolve",
    # material models
    "AUTO": "models", "HENCKY": "models", "J2_LOG": "models", "J2_SMALL": "models", "LINEAR_ELASTIC": "models",
    "MODELS": "models", "NEO_HOOKEAN": "models", "SVK": "models", "resolve_model": "models",
})
