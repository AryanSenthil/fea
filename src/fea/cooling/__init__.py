"""Correlation-based cooling: film coefficients and radiation for a conduction solve, without a flow solver.

A first-pass estimate for electronics cooling. It does not solve the air flow; see ``fea.cooling.model``.
Names load on first use, so importing the package loads neither NumPy nor SciPy.
"""

from fea._lazy import lazy

__getattr__, __dir__, __all__ = lazy(__name__, {
    "Correlation": "correlations",
    "FilmIteration": "coupling", "StudyThermalSolve": "coupling", "film_reevaluator": "coupling", "iterate_film": "coupling",
    "FluidState": "fluids", "air": "fluids", "water": "fluids",
    "BypassSplit": "heatsink", "HeatSinkEstimate": "heatsink", "OperatingPoint": "heatsink", "PlateFinHeatSink": "heatsink",
    "bypass_split": "heatsink", "fan_operating_point": "heatsink", "heat_sink_estimate": "heatsink",
    "heat_sink_pressure_drop": "heatsink", "split_duct_flow": "heatsink", "spreading_resistance": "heatsink",
    "system_curve": "heatsink",
    "CoolingConditions": "model", "Environment": "model", "FilmResult": "model", "Surface": "model",
    "conditions_for_faces": "model", "film_coefficient": "model", "surface_from_face": "model",
    # running a cooling study
    "run_cooling_study": "study", "supported": "study",
})
