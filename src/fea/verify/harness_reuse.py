"""What a stored case result was made with, and whether that is what a run asks for now.

``run_all`` writes every finished case to ``<workdir>/cases/<id>.json`` and can read it back in place of solving the
case again. A number read back must be one that this run would have produced, so each stored case carries a
fingerprint (``CaseReport.made_with``): short texts by name, compared one by one. It covers everything that enters
an answer: the case (geometry recipe, study, materials, mesh sizes, extensions), its targets, the settings of the
run, the source code of the engine, the installed packages, the CalculiX program and the machine.

What cannot be named makes a result that is never reused: a solve function handed in by the caller, source files
edited after this process loaded them, and a stored file from before there was a fingerprint.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import psutil

from fea.verify.harness_model import BROKEN_CODES, CaseReport

log = logging.getLogger(__name__)

#: Characters of a SHA-256 kept in a fingerprint.
DIGEST_LENGTH = 16
#: Folders of ``src/fea`` that take no part in a solve or in reading a number: an edit there keeps stored results.
NOT_IN_A_SOLVE = ("commands", "interfaces", "viz")
#: A part of a fingerprint that starts with this could not be named: it matches nothing, not even itself.
UNKNOWN = "unknown: "
#: Codes of a solve that used up its time limit. With the same limit it would do so again, so it is not repeated.
TIMEOUT_CODES = ("ccx_timeout", "solve_timeout")
#: Parts whose text is a digest, in words; the others are shown with their two values.
DIGESTS = {"case": "the definition of the case", "targets": "a target, its tolerance or how it is read",
           "source": "the source code of the engine", "packages": "the installed packages"}


def digest(value: Any) -> str:
    """A short SHA-256 of plain data, models and dataclasses, independent of the order of keys."""
    text = json.dumps(value, sort_keys=True, default=_plain, ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:DIGEST_LENGTH]


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    raise TypeError(f"{type(value).__name__} has no fingerprint")


def source_state(root: Path | None = None) -> str:
    """Digest of the engine's source files as they are on disk, or an unknown when this process may hold older ones."""
    root = root or Path(__file__).resolve().parents[1]
    total, newest = hashlib.sha256(), 0.0
    for path in sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        name = path.relative_to(root)
        if name.parts[0] in NOT_IN_A_SOLVE:
            continue
        data = path.read_bytes()
        total.update(f"{name.as_posix()}\0{len(data)}\0".encode())
        total.update(data)
        newest = max(newest, path.stat().st_mtime)
    if newest > psutil.Process().create_time():
        return UNKNOWN + "a source file was edited after this process started"
    return total.hexdigest()[:DIGEST_LENGTH]


@lru_cache(maxsize=1)
def _packages() -> str:
    """Digest of every installed package with its version, here and in the environment of the CPU solvers."""
    from fea.core.config import settings

    here = sorted(f"{d.name}=={d.version}" for d in importlib.metadata.distributions())
    oracle = sorted(p.name for p in (settings().oracle_env / "conda-meta").glob("*.json"))
    return digest([platform.python_version(), here, oracle])


@lru_cache(maxsize=1)
def _machine() -> str:
    """The computer in words: system, processor count and the card used for solves."""
    from fea.core.config import settings

    card = settings().gpu_device
    text = "no card"
    if card is not None:
        try:
            import pynvml

            pynvml.nvmlInit()
            try:  # the settings count cards in PCI order, as NVML does
                name = pynvml.nvmlDeviceGetName(pynvml.nvmlDeviceGetHandleByIndex(card))
                text = f"card {card} {name}, driver {pynvml.nvmlSystemGetDriverVersion()}"
            finally:
                pynvml.nvmlShutdown()
        except Exception as exc:  # noqa: BLE001  no driver or no such card: the solves run on the CPU
            log.info("card %s could not be read: %s", card, exc)
    return f"{platform.platform()}, {os.cpu_count()} processors, {text}"


@lru_cache(maxsize=4)
def _file_digest(path: Path, size: int, changed: int) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()[:DIGEST_LENGTH]


def calculix(build: str) -> str:
    """The CalculiX program of a build by the digest of its file, or that it is not there."""
    from fea.core.config import settings

    exe = settings().ccx_multisolver if build == "multisolver" else settings().ccx_conda
    if not exe.is_file():
        return f"{build}, not installed"
    stat = exe.stat()
    return f"{build} {_file_digest(exe, stat.st_size, stat.st_mtime_ns)}"


def fingerprint(case: Any, targets: Sequence[Any], settings: Mapping[str, Any], *, source: str,
                custom: Sequence[str] = ()) -> dict[str, str]:
    """Everything the numbers of ``case`` depend on. ``settings`` are those of the run, by the names a caller knows;
    ``source`` is ``source_state()``; ``custom`` names the backends whose solve function the caller supplied."""
    try:
        definition = digest(case.model_dump(mode="json", exclude={"targets"}, warnings=False))
        asked = digest([[t.name, float(t.value), t.unit, t.status, list(t.tolerances), t.extraction] for t in targets])
    except (AttributeError, TypeError, ValueError) as exc:
        definition = asked = f"{UNKNOWN}{type(exc).__name__}: {exc}"
    out = {"case": definition, "targets": asked, "source": source, "packages": _packages(), "machine": _machine()}
    for name, value in settings.items():
        out[name] = ", ".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)
    if custom:
        out["runner"] = f"{UNKNOWN}the solve function for {', '.join(sorted(custom))} was supplied by the caller"
    if "ccx" in settings.get("backends", ()):
        out["calculix"] = calculix(case.study.solver.ccx_build)
    return out


def differences(stored: Mapping[str, str], now: Mapping[str, str]) -> list[str]:
    """Why a stored result is not what a run with ``now`` would give; empty when it is."""
    if not stored:
        return ["it does not say what it was made with"]
    out = []
    for name in dict.fromkeys([*now, *stored]):
        a, b = stored.get(name), now.get(name)
        unknown = next((x for x in (a, b) if x is not None and x.startswith(UNKNOWN)), None)
        if unknown is not None:
            out.append(unknown.removeprefix(UNKNOWN))
        elif a != b:
            out.append(f"{DIGESTS[name]} changed" if name in DIGESTS and None not in (a, b)
                       else f"{name} was {a or 'not given'} and is {b or 'not given'}")
    return out


def read_stored(path: Path, now: Mapping[str, str]) -> tuple[CaseReport | None, str | None]:
    """The stored case when it can stand for a solve with ``now``; else None with the reason (None: nothing stored)."""
    if not path.is_file():
        return None, None
    try:
        report = CaseReport.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("the stored case %s could not be read: %s", path.name, exc)
        return None, "the stored result cannot be read"
    why = differences(report.made_with, now)
    if why:
        return None, "; ".join(why)
    if any(r.status == "failed" and r.code not in TIMEOUT_CODES for r in report.runs) or any(
            m.status == "failed" for m in report.meshes):
        return None, "a solve or a mesh of the earlier run failed"
    if broken := sorted({r.code for r in report.runs if r.code in BROKEN_CODES}):
        return None, f"the earlier run could not start a solve ({', '.join(broken)})"
    return report, None
