"""Engine errors. Each carries a stable ``code`` so MCP, HTTP and the CLI report the same thing."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _json_safe(value: Any) -> Any:
    """A copy of ``value`` as plain JSON data: NumPy numbers and arrays become numbers and lists, tuples and sets
    lists, and anything JSON does not know its text."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Mapping):
        return {(k if k is None or isinstance(k, (str, bool, int, float)) else str(k)): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        try:
            value = sorted(value)
        except TypeError:
            value = list(value)
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if callable(getattr(value, "tolist", None)):  # a NumPy scalar or array, without importing NumPy here
        return _json_safe(value.tolist())
    return str(value)


class FeaError(Exception):
    """Base error. ``code`` is stable; ``hint`` says what to do next; ``details`` should be JSON-safe
    (``to_dict`` makes it so: a NumPy number or array in it is reported as a plain number or list)."""

    code = "fea_error"
    http_status = 500
    exit_code = 1

    def __init__(self, message: str, *, code: str | None = None, hint: str | None = None, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.message = message
        if code:
            self.code = code
        self.hint = hint
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        """The error as plain JSON data (``details`` is copied, so the report can be changed freely)."""
        out: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.hint:
            out["hint"] = self.hint
        if self.details:
            out["details"] = _json_safe(self.details)
        return out


class InputError(FeaError):
    """The request is wrong: bad value, missing field, unknown id."""

    code = "invalid_input"
    http_status = 422
    exit_code = 2


class UnitError(InputError, ValueError):
    """A quantity has a missing, unknown or wrong-dimension unit."""

    code = "unit_error"


class NotFoundError(InputError):
    code = "not_found"
    http_status = 404


class NotSupportedError(FeaError):
    """Valid request that this build cannot do yet."""

    code = "not_supported"
    http_status = 501
    exit_code = 3


class GeometryError(FeaError):
    code = "geometry_error"
    http_status = 422


class GateFailure(GeometryError):
    """The geometry gate found a blocking problem; nothing downstream may run."""

    code = "geometry_gate_failed"


class SelectionError(InputError):
    """A face or body selector matched nothing, or matched ambiguously."""

    code = "selection_error"


class MeshError(FeaError):
    code = "mesh_error"


class SolverError(FeaError):
    code = "solver_error"


class ConvergenceError(SolverError):
    code = "not_converged"


class ToolMissingError(FeaError):
    """An external program or environment (CalculiX, the oracle environment, a GPU) is not available."""

    code = "tool_missing"
    http_status = 503


class JobCancelled(FeaError):
    code = "cancelled"
    http_status = 499
