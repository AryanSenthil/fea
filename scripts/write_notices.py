"""Write ``docs/third-party.md``: every program and package this project installs, with the licence it states.

    .venv\\Scripts\\python.exe scripts\\write_notices.py            write the file
    .venv\\Scripts\\python.exe scripts\\write_notices.py --check    exit 1 when it does not list what the lock files hold

Names and versions come from ``uv.lock``, ``oracle/pixi.lock`` and ``tools.lock.json``. The licence of a Python package is
what the installed package says about itself, so write the file in a complete environment (``uv sync --locked``). The check
reads the lock files only. ``tests/interfaces/test_docs_reference.py`` runs it.
"""

import argparse
import importlib.metadata
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs" / "third-party.md"
PROJECT = "fea-engine"

HEAD = """\
# Programs and packages of others

<!-- Written by scripts/write_notices.py from the lock files and the installed packages. Do not edit: run the script. -->

What this project installs beside its own code, with the licence that each one states about itself. This is a list, not
legal advice: the licence texts come with the packages and apply. None of these packages is in the repository. Passing
on a build that holds them would bring further duties, most of all for those under GPL and AGPL terms and those of NVIDIA
and Intel.

Two sources that restrict use, and not only passing on, are left out by the project's plan: FluidX3D (non-commercial)
and the data of MatWeb.
"""


def python_packages() -> dict[str, tuple[str, str]]:
    """Name -> (version, what it is needed for) for every package of ``uv.lock`` but this project."""
    packages = {p["name"]: p for p in tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))["package"]}
    own = packages.pop(PROJECT)
    groups = own.get("dev-dependencies", {})
    found: dict[str, tuple[str, str]] = {}
    for purpose, first in (("the engine", own["dependencies"]), ("tests and development", groups.get("dev", [])),
                           ("comparison, not installed by default", groups.get("compare", []))):
        waiting, seen = [(d["name"], tuple(d.get("extra", ()))) for d in first], set()
        while waiting:
            name, extras = item = waiting.pop()
            if item in seen or name not in packages:
                continue
            seen.add(item)
            package = packages[name]
            found.setdefault(name, (package["version"], purpose))
            more = [*package.get("dependencies", []), *(d for e in extras for d in package.get("optional-dependencies", {}).get(e, []))]
            waiting += [(d["name"], tuple(d.get("extra", ()))) for d in more]
    for name, package in packages.items():
        found.setdefault(name, (package["version"], "another system than this one"))
    return dict(sorted(found.items()))


def solver_packages() -> list[tuple[str, str, str]]:
    """(name, version, licence) of the conda packages of the reference solvers."""
    import yaml

    rows = {}
    for package in yaml.safe_load((ROOT / "oracle" / "pixi.lock").read_text(encoding="utf-8"))["packages"]:
        name, version, _ = package["conda"].rsplit("/", 1)[1].rsplit("-", 2)
        rows[name] = (name, version, package.get("license") or "not stated")
    return sorted(rows.values())


def stated_licence(name: str) -> str:
    """The licence an installed Python package states: its expression, else its short text, else its classifiers."""
    try:
        about = importlib.metadata.metadata(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed when this list was written"
    if about.get("License-Expression"):
        return about["License-Expression"]
    classes = [c.rsplit(" :: ", 1)[1] for c in about.get_all("Classifier") or [] if c.startswith("License :: ") and c.count(" :: ") > 1]
    text = " ".join((about.get("License") or "").split())
    if text and len(text) <= 60:
        return text
    return ", ".join(classes) or "not stated in the package's data"


def table(head: list[str], rows: list[tuple[str, ...]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(cell.replace("|", "\\|") for cell in line) + " |" for line in lines) + "\n"


def render() -> str:
    tools = json.loads((ROOT / "tools.lock.json").read_text(encoding="utf-8"))
    python = [(f"`{name}`", version, stated_licence(name), purpose) for name, (version, purpose) in python_packages().items()]
    parts = [HEAD, "## Programs fetched by themselves\n",
             "From `tools.lock.json`. Their licences are in their own projects.\n",
             table(["Name", "Version", "From"], [(f"`{n}`", t["version"], t.get("url") or t["source"]) for n, t in tools.items() if not n.startswith("_")]),
             "## Python packages\n", "From `uv.lock`.\n", table(["Name", "Version", "Licence", "For"], python),
             "## Reference solvers\n", "The conda packages of `oracle/pixi.lock`, in an environment of their own.\n",
             table(["Name", "Version", "Licence"], [(f"`{n}`", v, lic) for n, v, lic in solver_packages()])]
    return "\n".join(parts)


def listed(text: str) -> list[tuple[str, str]]:
    """The (name, version) rows of the written file."""
    return re.findall(r"(?m)^\| `([^`]+)` \| ([^|]+?) \|", text)


def main() -> int:
    parser = argparse.ArgumentParser(description="Write docs/third-party.md from the lock files.")
    parser.add_argument("--check", action="store_true", help="exit 1 when the file does not list what the lock files hold; write nothing")
    if not parser.parse_args().check:
        TARGET.write_text(render(), encoding="utf-8", newline="\n")
        print(f"written: {TARGET}")
        return 0
    tools = json.loads((ROOT / "tools.lock.json").read_text(encoding="utf-8"))
    wanted = [(n, t["version"]) for n, t in tools.items() if not n.startswith("_")]
    wanted += [(n, v) for n, (v, _) in python_packages().items()] + [(n, v) for n, v, _ in solver_packages()]
    there = listed(TARGET.read_text(encoding="utf-8")) if TARGET.is_file() else []
    if sorted(wanted) == sorted(there):
        return 0
    print("docs/third-party.md is out of date: run scripts/write_notices.py", file=sys.stderr)
    for sign, rows in (("-", set(there) - set(wanted)), ("+", set(wanted) - set(there))):
        for name, version in sorted(rows):
            print(f"{sign} {name} {version}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
