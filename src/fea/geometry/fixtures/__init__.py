"""Parametric test parts built in OpenCascade and written as STEP with named faces and bodies.

Good parts carry closed-form volumes; broken parts carry one defect each for the geometry gate.
Parameters are millimetres; every fact a ``FixtureFile`` reports is SI. Test infrastructure only:
the engine itself never imports this package.
"""

from .catalog import build, catalog, file_stem, variants
from .export import write_step
from .model import BodyFacts, FaceFacts, Fault, FixtureFile, FixtureSpec, NamedFaceFacts
from .readback import ReadBack, read_step

__all__ = [
    "BodyFacts",
    "FaceFacts",
    "Fault",
    "FixtureFile",
    "FixtureSpec",
    "NamedFaceFacts",
    "ReadBack",
    "build",
    "catalog",
    "file_stem",
    "read_step",
    "variants",
    "write_step",
]
