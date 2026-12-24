"""Linear solvers: one front door (``solve_linear``, ``factorize``) over cuDSS, CHOLMOD, MUMPS and SuperLU.

Names load on first use, so importing the package loads neither NumPy nor a GPU library. The contract every
backend follows is in ``fea.solvers.base``, the eigenvalue engine in ``fea.solvers.eigen`` and the GPU solver in
``fea.solvers.gpu``.
"""

from fea._lazy import lazy

__getattr__, __dir__, __all__ = lazy(__name__, {
    # solving
    "FactoredSystem": "api", "factorize": "api", "solve_linear": "api", "componentwise_error": "api",
    # which backends there are, and which would be tried
    "available_backends": "api", "backend_chain": "api", "gpu_present": "api",
    # start-up cost and idle worker processes
    "close_pooled_solvers": "api", "warm_up": "api",
})
