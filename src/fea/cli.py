"""Entry point of the ``fea`` command (``fea = "fea.cli:main"``); also ``python -m fea.cli``.

``fea version`` and help on the root, a group or a built-in are answered without importing any
command module, so they need no NumPy, GPU or CAD packages; so are ``fea job ...``, ``fea stop`` and ``fea mcp-headers``.
A command imports its own module only. ``fea serve``, ``commands``, ``schema`` and mistyped names load them
all (a module that fails to import is reported by ``fea commands --debug`` instead of taking the CLI down).
"""

import signal
import sys
from collections.abc import Sequence


def _utf8_streams() -> None:
    """Standard output and standard error are UTF-8 in every case: a pipe, a file, a console and the null device.

    On Windows the null device passes for a terminal and would take the ANSI code page, which has no "ν": a command
    whose output went there failed while printing, after its work was done. Nothing a stream cannot take is an error.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _ctrl_break_is_interrupt() -> None:
    """On Windows, treat Ctrl+Break like Ctrl+C, so a parent process can stop the CLI cleanly."""
    sigbreak = getattr(signal, "SIGBREAK", None)
    if sigbreak is None:
        return

    def handler(signum: int, frame: object) -> None:
        raise KeyboardInterrupt

    try:
        signal.signal(sigbreak, handler)
    except ValueError:  # not the main thread
        pass


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``fea`` command line and return its exit code."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    if argv is None:
        _utf8_streams()
        _ctrl_break_is_interrupt()
    from fea.interfaces import cli

    try:
        leading, rest = cli.split_leading_globals(tokens)
    except cli.CliUsageError as exc:
        return cli.report_error(cli.Globals(), exc)
    if rest in (["version"], ["--version"]):
        from fea import __version__

        g = cli.Globals(**leading)
        cli.emit(g, {"version": __version__}, text=f"fea {__version__}")
        return cli.EXIT_OK
    if rest == ["mcp-headers"]:  # Claude Code runs it on every connection and gives it 10 s
        return cli.print_mcp_headers()
    return cli.run(cli.app_for(rest, cli.static_index()), rest, leading)


def cli_fingerprint() -> dict[str, str]:
    """Per command, a hash of the input and output JSON schemas the CLI options are generated from.

    The schemas are exactly the ones ``fea.interfaces.cli.plan_parameters`` reads. They are hashed
    with ``fea.interfaces.http.schema_hash`` (canonical form: refs inlined, titles dropped, sorted
    keys, sha256 cut to 16 hex), so the result compares directly with ``registry_fingerprint()``
    and the MCP adapter. Without the HTTP module it falls back to
    ``fea.interfaces.cli.schema_fingerprint`` (full sha256 of the raw schemas with sorted keys).
    """
    import importlib.util

    from fea.interfaces import cli

    cli.load_commands_tolerant()
    from fea.engine.registry import REGISTRY

    hasher = cli.schema_fingerprint
    if importlib.util.find_spec("fea.interfaces.http") is not None:
        from fea.interfaces.http import schema_hash

        hasher = schema_hash
    return {name: hasher(*cli.schema_pair(spec)) for name, spec in sorted(REGISTRY.items())}


if __name__ == "__main__":
    sys.exit(main())
