"""``verify/targets.yaml``: every target of every case, written from the case modules.

The file is a readable, checked-in copy; the case modules are the source. A test compares the two, so a
changed target shows up in review. Regenerate it with ``python -m fea.verify.cases``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from fea.core.config import project_root
from fea.core.errors import InputError

from .base import BenchmarkCase, Citation, Target
from .registry import all_cases

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
HEADER = """\
# Verification targets: one entry per benchmark case, with every number the harness compares.
# Generated from src/fea/verify/cases by `python -m fea.verify.cases`; do not edit by hand.
# Values are SI. A target misses a band when |computed - value| > max(relative * |value|, absolute).
# Tolerances are suggestions for the owner to review. status: confirmed = checked against its source or a
# closed form; unconfirmed = not to be used as a pass criterion.
"""


def default_path() -> Path:
    """``verify/targets.yaml`` in the project root."""
    return project_root() / "verify" / "targets.yaml"


def _citation(c: Citation) -> dict[str, Any]:
    return c.model_dump(exclude_none=True)


def _target(t: Target) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": t.name,
        "quantity": t.quantity,
        "value": t.value,
        "unit": t.unit,
        "tolerances": [tol.model_dump(exclude_none=True) for tol in t.tolerances],
        "status": t.status,
        "basis": t.basis,
        "citation": _citation(t.citation),
        "confirmation": t.confirmation,
        "extraction": t.extraction.model_dump(exclude_none=True, mode="json"),
    }
    if t.formula:
        entry["formula"] = t.formula
    if t.correction:
        entry["correction"] = t.correction
    return entry


def _case(c: BenchmarkCase) -> dict[str, Any]:
    return {
        "id": c.id,
        "title": c.title,
        "study_type": c.study_type.value,
        "tier": c.tier,
        "needs_ccx": c.needs_ccx,
        "source": _citation(c.source),
        "targets": [_target(t) for t in c.targets],
    }


def targets_document() -> dict[str, Any]:
    """The content of the targets file as plain data."""
    return {"schema_version": SCHEMA_VERSION, "cases": [_case(c) for c in all_cases().values()]}


def targets_text() -> str:
    """The exact text of the targets file."""
    body = yaml.dump(targets_document(), Dumper=_Dumper, sort_keys=False, allow_unicode=False, width=110)
    return HEADER + body


class _Dumper(yaml.SafeDumper):
    """Writes repeated objects in full instead of as YAML anchors."""

    def ignore_aliases(self, data: Any) -> bool:
        return True


def write_targets_yaml(path: str | Path | None = None) -> Path:
    """Write the targets file (default: ``verify/targets.yaml`` in the project root) and return its path."""
    target = Path(path) if path is not None else default_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(targets_text(), encoding="utf-8", newline="\n")
    log.info("wrote %s", target)
    return target


def load_targets_yaml(path: str | Path | None = None) -> dict[str, Target]:
    """Read a targets file back as ``{"case_id.target_name": Target}``."""
    source = Path(path) if path is not None else default_path()
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        raise InputError(f"{source} is not a targets file of schema version {SCHEMA_VERSION}",
                         hint="regenerate it with write_targets_yaml()")
    return {f"{c['id']}.{t['name']}": Target.model_validate(t) for c in data["cases"] for t in c["targets"]}
