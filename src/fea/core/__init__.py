"""Shared contracts: units, errors, mesh, geometry, materials, study spec, results, workspace, config.

Engines import from here and never from each other's internals.

The names below are loaded on first use, so ``import fea.core.config`` or ``import fea.core.errors`` (which the
command-line tool and the engine process do at start) does not pay for pint, NumPy and the study models.
"""

from importlib import import_module

_EXPORTS = {
    "ConvergenceError": "errors", "FeaError": "errors", "GateFailure": "errors", "GeometryError": "errors",
    "InputError": "errors", "JobCancelled": "errors", "MeshError": "errors", "NotFoundError": "errors",
    "NotSupportedError": "errors", "SelectionError": "errors", "SolverError": "errors",
    "ToolMissingError": "errors", "UnitError": "errors",
    "LIBRARY": "materials", "Material": "materials", "get_material": "materials",
    "Mesh": "mesh",
    "Assumption": "results", "Check": "results", "ConfidenceCard": "results", "Provenance": "results",
    "ResultSet": "results", "ResultStep": "results",
    "StudySpec": "study", "StudyType": "study",
    "Workspace": "workspace",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'fea.core' has no attribute '{name}'")
    value = getattr(import_module(f"fea.core.{module}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
