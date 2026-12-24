"""CalculiX as a solver backend: write a deck, run it, read the results back into the platform's contract.

``run_ccx_study`` does the whole trip for one study. The pieces it joins are exported too. Names are loaded
on first use, so importing this package does not load NumPy or the study models.
"""

from importlib import import_module

_EXPORTS = {
    "run_ccx_study": "solve",
    "write_deck": "model",
    "run_ccx": "runner",
    "read_frd": "frd", "to_result_steps": "frd",
    "read_dat": "dat", "read_ccx_json": "dat", "ip_stress": "dat",
    "build_steps": "steps_linear",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'fea.ccx' has no attribute '{name}'")
    value = getattr(import_module(f"fea.ccx.{module}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
