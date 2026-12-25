"""Write ``docs/commands.md`` from the command registry, the command line and the HTTP app.

    .venv\\Scripts\\python.exe scripts\\write_reference.py            write the file
    .venv\\Scripts\\python.exe scripts\\write_reference.py --check    exit 1 when the file is out of date; write nothing

``tests/interfaces/test_docs_reference.py`` runs the check.
"""

import argparse
import secrets
import sys
from pathlib import Path

TARGET = Path(__file__).resolve().parents[1] / "docs" / "commands.md"

HEAD = """\
# Command reference

<!-- Written by scripts/write_reference.py from the program itself. Do not edit: change the command and run the script. -->

One registry of {n} commands is behind the command line, the HTTP API and the MCP server. The same name is written in
three ways, for example `study.run`:

| Command line | HTTP | MCP tool |
|---|---|---|
| `fea study run` | `POST /api/commands/study.run` | `study_run` |

An underscore in a name is a hyphen on the command line: `results.export_vtu` is `fea results export-vtu`.

This page lists names. For the meaning, type and default of every argument ask the program: `fea study run --help`,
`fea schema study.run` (the JSON schemas), or `fea schema study.update solver.extra` (what goes inside one field).

In the tables, **job** means that it runs as a job with progress and can be cancelled, **writes** that it changes the
workspace, **GPU** that it always needs a graphics card (other commands may use one, depending on their arguments).
An argument in **bold** must be given.
"""

HTTP_TEXT = """\
Address: `http://127.0.0.1:47815`, on this machine only; `FEA_ENGINE_PORT` changes the port. Every request except
`GET /api/health` needs the header `Authorization: Bearer <token>`; `fea serve` keeps the token in the folder `.fea` of
the user profile. The full description is at `/openapi.json`.

A command takes its arguments as one JSON object: `POST /api/commands/<name>`. A command that is a job answers 202 with
the job record; `?wait=<seconds>` waits for the result, and the header `Idempotency-Key` makes a repeated request return
the same job. `?job_time_limit_s=<seconds>` and `?job_memory_limit_gb=<GB>` limit this one job, as `--job-time-limit` and
`--job-memory-limit` do on the command line. An error answers with `error.code`, `error.message` and `error.hint`.
"""

MCP_TEXT = """\
Address: `http://127.0.0.1:47815/mcp`, with the same token. `docs/mcp.json.example` connects Claude Code and looks the
token up by itself. There is one tool for each command above, and `job_get`, `job_list`, `job_wait` and `job_cancel`.
"""


def cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines) + "\n"


def arguments(spec) -> str:
    from fea.engine.registry import input_schema

    schema = input_schema(spec.input_model)
    required = set(schema.get("required", ()))
    return ", ".join(f"**`{name}`**" if name in required else f"`{name}`" for name in schema.get("properties", {})) or "none"


def render() -> str:
    from fea.engine.registry import load_commands
    from fea.interfaces import cli
    from fea.interfaces.http import create_app

    specs = dict(sorted(load_commands().items()))
    parts = [HEAD.format(n=len(specs)), "## Commands\n"]
    for group in dict.fromkeys(name.split(".")[0] for name in specs):
        rows = []
        for name, spec in specs.items():
            if name.split(".")[0] == group:
                kind = ", ".join(word for word, on in (("job", spec.long_running), ("writes", not spec.read_only), ("GPU", spec.gpu)) if on)
                rows.append([f"`{name}`", cell(spec.summary), kind or "reads", arguments(spec)])
        parts += [f"### {group}\n", table(["Command", "What it does", "Kind", "Arguments"], rows)]

    app = cli.build_app(specs)
    rows = [[f"`fea {name}`", cell(app[name].help)] for name in cli.BUILTINS]
    rows += [[f"`fea {short}`", f"Short for `{cli.cli_path(name)}`."] for short, name in cli.ALIASES.items()]
    parts += ["## Only on the command line\n", table(["Command", "What it does"], rows),
              "These options go right after `fea`; most are also taken after the command:\n",
              table(["Option", "Meaning"], [[f"`{o.flag}`", cell(o.help)] for o in cli.GLOBAL_OPTIONS])]

    # the app is only described, never served, so it needs no engine and its token is thrown away
    paths = create_app(object(), token=secrets.token_urlsafe(32)).openapi()["paths"]
    rows = [[f"`{method.upper()} {path}`", cell(op.get("summary", "")), ", ".join(f"`{p['name']}`" for p in op.get("parameters", ())) or "none"]
            for path, ops in paths.items() for method, op in ops.items() if "x-fea-command" not in op]
    parts += ["## HTTP\n", HTTP_TEXT, table(["Request", "What it does", "Parameters"], rows), "## MCP\n", MCP_TEXT]
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description="Write docs/commands.md from the command registry.")
    parser.add_argument("--check", action="store_true", help="exit 1 when the file is out of date; write nothing")
    check = parser.parse_args().check
    text = render()
    if not check:
        TARGET.write_text(text, encoding="utf-8", newline="\n")
        print(f"written: {TARGET}")
        return 0
    old = TARGET.read_text(encoding="utf-8") if TARGET.is_file() else ""
    if old == text:
        return 0
    before, after = set(old.splitlines()), set(text.splitlines())
    print("docs/commands.md is out of date: run scripts/write_reference.py", file=sys.stderr)
    for line in [f"- {x}" for x in old.splitlines() if x not in after] + [f"+ {x}" for x in text.splitlines() if x not in before]:
        print(line, file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
