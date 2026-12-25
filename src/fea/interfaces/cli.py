"""The ``fea`` command line, generated from the command registry.

Every registry command becomes a sub-command: ``geometry.import`` is ``fea geometry import``. The
options come from the command's input JSON schema (the same schema MCP and HTTP publish): scalar
fields become options (required ones may also be given by position), booleans become
``--x/--no-x`` flags, quantities take text with units (``--size "2 mm"``), and nested models,
lists and dicts take JSON: text, ``@file.json`` or ``-`` (standard input), see ``cli_json``. The whole
input may instead be given with ``--json`` in the same forms; explicit options override it. A relative
file path counts from the folder the command is typed in, whatever folder the engine runs in.

The CLI is a thin client: it talks to the running engine over HTTP (``fea.interfaces.client``),
or with ``--local`` runs the command in this process on a ``LocalEngine``. When standard output is
not a terminal, or with ``--output json``, it holds exactly one JSON document (the command's output
model, or ``{"error": ...}``); ``job events --follow`` prints one per line instead. On a terminal the
default is readable text. Progress and notes go to standard error. JSON has no NaN or infinity: such
a number is refused as input and printed as null, with a note, in output.

This module imports only the standard library at load time, so ``fea --help`` stays
fast; the engine, the registry and pydantic models are imported when a command needs them, and
``app_for`` imports only the command module that a command line names.
"""

import ast
import contextlib
import hashlib
import importlib
import importlib.util
import inspect
import itertools
import json
import keyword
import logging
import math
import os
import re
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from fea.interfaces import cli_json
from fea.interfaces.cli_schema import deref, explain_field, has_fields, schema_kind
from fea.interfaces.cli_text import (
    cli_words,
    data_in_cli_words,
    render_text,
    table,
    text_width,
    wrap,
    wrap_report,
)

if TYPE_CHECKING:  # cyclopts is imported where it is used, so `fea version` does not pay for it
    from cyclopts import App

log = logging.getLogger(__name__)

# ------------------------------------------------------------------ constants
#: Exit codes. A ``FeaError`` exits with its own ``exit_code`` (2 invalid input, 3 not supported, 1 otherwise).
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_TIMEOUT = 124  # --timeout passed while waiting for a job (same code as the coreutils `timeout`)
EXIT_INTERRUPTED = 130  # Ctrl+C (or Ctrl+Break), after asking the engine to cancel the job being waited for

#: How often the CLI looks for new job events while waiting (seconds).
PROGRESS_POLL_S = 0.2
#: After Ctrl+C, how long to wait for the engine to confirm the job stopped before exiting (seconds).
CANCEL_CONFIRM_S = 5.0
#: Extra modules that register commands, loaded after ``fea.commands`` (comma-separated module names).
ENV_EXTRA_MODULES = "FEA_EXTRA_COMMAND_MODULES"
#: Line width of help text written to a pipe: wide, so an AI client gets one line per option.
PIPE_HELP_WIDTH = 1000
#: Set to 1 to print tracebacks of unexpected errors on standard error.
ENV_DEBUG = "FEA_DEBUG"

HELP_FLAGS = ("--help", "-h")
JSON_FLAG = "--json"
_RESERVED_FLAGS = frozenset({*HELP_FLAGS, "--version"})
_POSITIONAL_KINDS = frozenset({"string", "int", "number", "quantity", "enum"})
_LAZY_PREFIX = "_fea_lazy_"
#: Short top-level names for registry commands: ``fea doctor`` is ``fea system doctor``. A registry command
#: or group that has the short name itself wins, and an alias whose command is not registered is left out.
ALIASES = {"doctor": "system.doctor"}
#: Commands built in here, beside the registry's, with their sub-commands. A registry command or group cannot have one of
#: these names; a registry group "job" shares the built-in one.
BUILTINS: dict[str, frozenset[str]] = {
    "serve": frozenset(), "stop": frozenset(), "mcp-headers": frozenset(), "mcp-stdio": frozenset(), "commands": frozenset(), "schema": frozenset(),
    "version": frozenset(), "job": frozenset({"get", "list", "cancel", "wait", "events"}),
}
#: The address Claude Code is connecting to, which it gives to a ``headersHelper`` command.
ENV_MCP_URL = "CLAUDE_CODE_MCP_SERVER_URL"
#: Commands whose output holds a finished report of all its other fields: text output prints that field only.
WHOLE_REPORTS = {"results.confidence": "text"}
#: The same for a text made to be kept in a file: it is printed as it is, without line breaks or command names of this program.
EXPORTED_TEXTS = {"results.export_card": "text"}
JSON_METAVAR = "JSON|@FILE|-"

ROOT_HELP = (
    "Local FEA engine: every engine command, with JSON on standard output.\n\n"
    "Commands talk to the running engine (`fea serve` starts it, `fea stop` stops it); add --local to run one in this process instead. "
    "`fea commands` lists every command, `fea <group> <command> --help` shows its options, "
    "`fea schema <command> <field>` explains what goes inside one of them (`fea schema study.update solver.extra`), "
    "and `fea schema <command>` prints its input and output JSON schemas. An option that takes JSON also takes \"@file.json\" or - (standard input), "
    "and single quotes in place of double ones: \"{'by': 'id', 'ids': [3]}\" works in every shell. Exit codes: 0 success, 2 invalid input "
    "(including unit errors), 3 not supported, 124 wait timeout, 130 interrupted, 1 any other error."
)


@cache
def _global_group() -> Any:
    from cyclopts import Group

    return Group("Global options", sort_key=100)


class CliUsageError(Exception):
    """A command-line mistake found before any command runs (exit code 2)."""

    code = "invalid_input"
    exit_code = EXIT_USAGE

    def __init__(self, message: str, hint: str | None = None):
        super().__init__(message)
        self.message, self.hint = message, hint

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, **({"hint": self.hint} if self.hint else {})}


class CliInterrupted(Exception):
    """Ctrl+C (or Ctrl+Break) stopped the command (exit code 130)."""

    code = "interrupted"
    exit_code = EXIT_INTERRUPTED

    def __init__(self, message: str = "interrupted", details: dict[str, Any] | None = None):
        super().__init__(message)
        self.message, self.details = message, details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, **({"details": self.details} if self.details else {})}


# ------------------------------------------------------------- global options
@dataclass
class Globals:
    """Options that every command accepts, before or after the command name."""

    local: bool = False
    url: str | None = None
    token_file: str | None = None
    output: str | None = None  # None: json when standard output is not a terminal, else text
    wait: bool = True
    timeout: float | None = None
    quiet: bool = False

    @property
    def fmt(self) -> str:
        if self.output:
            return self.output
        isatty = getattr(sys.stdout, "isatty", None)
        return "text" if isatty is not None and isatty() else "json"


@dataclass(frozen=True)
class _GlobalOpt:
    attr: str
    flag: str
    type: Any
    help: str
    metavar: str | None = None
    negative: bool = False  # offer --no-<flag>

    @property
    def pname(self) -> str:
        return f"fea_g_{self.attr}"

    @property
    def is_flag(self) -> bool:
        return self.type is bool


GLOBAL_OPTIONS: tuple[_GlobalOpt, ...] = (
    _GlobalOpt("local", "--local", bool, "Run in this process on a fresh in-process engine; no server needed."),
    _GlobalOpt("url", "--url", str, "Engine address, e.g. http://127.0.0.1:47815 (default: FEA_ENGINE_URL, then the discovery file of `fea serve`).", "URL"),
    _GlobalOpt("token_file", "--token-file", str, "File holding the engine's bearer token (default: FEA_ENGINE_TOKEN, then the discovery file).", "PATH"),
    _GlobalOpt("output", "--output", Literal["json", "text"], "json (one document, the default when standard output is not a terminal) or text."),
    _GlobalOpt("wait", "--wait", bool, "Long-running commands: wait for the result and show progress on standard error (default). --no-wait prints the job record and returns.", negative=True),
    _GlobalOpt("timeout", "--timeout", float, "Long-running commands: stop waiting after this many seconds (exit 124). The job keeps running in the engine; with --local it is cancelled.", "SECONDS"),
    _GlobalOpt("quiet", "--quiet", bool, "No progress lines or notes on standard error; errors are still shown."),
)
_GLOBAL_BY_FLAG = {g.flag: g for g in GLOBAL_OPTIONS}

_LEADING: ContextVar[dict[str, Any] | None] = ContextVar("fea_cli_leading_globals", default=None)
_TOKENS: ContextVar[tuple[str, ...]] = ContextVar("fea_cli_tokens", default=())  # the command line being run


def _global_parameter(opt: _GlobalOpt, show: bool) -> inspect.Parameter:
    from cyclopts import Parameter

    cparam = Parameter(name=opt.flag, help=opt.help, group=_global_group(), metavar=opt.metavar,
                       negative=None if opt.negative else (), show=show)
    return inspect.Parameter(opt.pname, inspect.Parameter.KEYWORD_ONLY, default=None,
                             annotation=Annotated[opt.type | None, cparam])


def _checked_timeout(value: float) -> float:
    """Refuse a --timeout that no clock can reach: NaN never expires, and a negative one is a mistake."""
    if not math.isfinite(value) or value < 0:
        raise CliUsageError(f"--timeout must be zero or a positive number of seconds, not {value:g}")
    return value


def _convert_global(opt: _GlobalOpt, text: str) -> Any:
    if opt.attr == "output":
        if text not in ("json", "text"):
            raise CliUsageError(f"--output must be json or text, not '{text}'")
        return text
    if opt.attr == "timeout":
        try:
            value = float(text)
        except ValueError:
            raise CliUsageError(f"--timeout expects a number of seconds, not '{text}'") from None
        return _checked_timeout(value)
    return text


def split_leading_globals(argv: Sequence[str]) -> tuple[dict[str, Any], list[str]]:
    """Take the global options written before the command name (``fea --local geometry import ...``)."""
    values: dict[str, Any] = {}
    tokens = list(argv)
    i = 0
    while i < len(tokens):
        flag, eq, inline = tokens[i].partition("=")
        if flag == "--no-wait" and not eq:
            values["wait"] = False
            i += 1
            continue
        opt = _GLOBAL_BY_FLAG.get(flag)
        if opt is None:
            break
        if opt.is_flag:
            if eq:
                raise CliUsageError(f"{flag} is a flag and takes no value")
            values[opt.attr] = True
            i += 1
            continue
        if eq:
            text, i = inline, i + 1
        elif i + 1 < len(tokens):
            text, i = tokens[i + 1], i + 2
        else:
            raise CliUsageError(f"{flag} needs a value")
        values[opt.attr] = _convert_global(opt, text)
    return values, tokens[i:]


def resolve_globals(trailing: Mapping[str, Any] | None = None) -> Globals:
    """Globals from the leading options of this invocation, overridden by options after the command name."""
    values = dict(_LEADING.get() or {})
    values.update({k: v for k, v in (trailing or {}).items() if v is not None})
    if values.get("timeout") is not None:
        _checked_timeout(values["timeout"])
    return Globals(**values)


# -------------------------------------------------------- output and errors
class OutputLost(Exception):
    """Standard output cannot be written: whoever read the pipe is gone, or the disk is full (exit code 1)."""

    code = "output_failed"
    exit_code = EXIT_ERROR

    def __init__(self, cause: OSError):
        super().__init__(f"the output could not be written: {cause.strerror or cause}")

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": str(self), "hint": "the program that reads the output ended early, or the disk is full"}


def _write(stream: Any, text: str) -> None:
    stream.write(text if text.endswith("\n") else text + "\n")
    stream.flush()


def _write_output(text: str) -> None:
    """Write to standard output; if that fails it is closed for good, so nothing tries again (Python would at exit)."""
    try:
        _write(sys.stdout, text)
    except OSError as exc:
        with contextlib.suppress(OSError, ValueError):
            null = os.open(os.devnull, os.O_WRONLY)
            os.dup2(null, sys.stdout.fileno())
            os.close(null)
        raise OutputLost(exc) from exc


def note(g: Globals, text: str) -> None:
    """A line for people on standard error (silenced by --quiet)."""
    if not g.quiet:
        _write(sys.stderr, text)


def _finite(value: Any) -> Any:
    """``value`` with every NaN and infinity replaced by None, as the HTTP interface sends them."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def _json_text(data: Any) -> str:
    """One line of valid JSON; numbers JSON cannot hold become null, with a warning on standard error."""
    try:
        return json.dumps(data, ensure_ascii=True, allow_nan=False, default=str)
    except ValueError:
        text = json.dumps(_finite(data), ensure_ascii=True, allow_nan=False, default=str)
        _write(sys.stderr, "warning: the output has NaN or infinite numbers, which JSON cannot hold; they are printed as null")
        return text


def emit(g: Globals, data: Any, text: str | None = None) -> None:
    """Print one result: a JSON document, or a readable rendering with --output text."""
    if g.fmt == "json":
        _write_output(_json_text(data))
    else:
        _write_output(text if text is not None else render_text(data_in_cli_words(data, _command_names()), width=text_width()))


def _rows_text(rows: list[dict[str, Any]]) -> str:
    return "\n".join(table(rows, width=text_width()))


@cache
def _indexed_names() -> frozenset[str]:
    return frozenset(e.name for e in static_index() or ())


def _command_names() -> frozenset[str]:
    """Every known command, read from the source, so that no command module is imported for a message."""
    registry = sys.modules.get("fea.engine.registry")
    return _indexed_names() | frozenset(registry.REGISTRY if registry is not None else ())


def output_text(spec: Any, data: Any) -> str | None:
    """The command's own plain-text report of its output, or None when it has none (``render_text`` is used then).

    An output model with a ``text()`` method (the doctor's report) prints that; a ``ConfidenceCard`` prints
    ``fea.studies.confidence.card_text``; a command in ``WHOLE_REPORTS`` prints the report in its output, and one in
    ``EXPORTED_TEXTS`` prints its text unchanged. ``data`` is the JSON form, so this works in process, over HTTP and for job results.
    """
    model = spec.output_model
    if model is None or not isinstance(data, dict):
        return None
    exported = data.get(EXPORTED_TEXTS.get(spec.name, ""))
    if isinstance(exported, str) and exported:
        return exported
    report = data.get(WHOLE_REPORTS.get(spec.name, ""))
    if isinstance(report, str) and report:
        return wrap_report(cli_words(report, _command_names()), text_width())
    results = sys.modules.get("fea.core.results")  # loaded already if the model is a confidence card; it imports NumPy
    if results is not None and issubclass(model, results.ConfidenceCard):
        from fea.studies.confidence import card_text as renderer
    elif "text" not in model.model_fields and callable(getattr(model, "text", None)):
        renderer = model.text
    else:
        return None
    try:
        return wrap_report(cli_words(renderer(model.model_validate(data)), _command_names()), text_width())
    except Exception as exc:  # noqa: BLE001 - e.g. an engine of another version; the result must still be shown
        log.warning("the text report of %s failed (%s: %s); printing its fields instead", spec.name, type(exc).__name__, exc)
        return None


def emit_output(g: Globals, spec: Any, data: Any) -> None:
    """Print a command's output: JSON, or with --output text its own report when it has one."""
    emit(g, data, text=None if g.fmt == "json" else output_text(spec, data))


def _error_parts(exc: BaseException) -> tuple[dict[str, Any], int]:
    """The ``{"code", "message", "hint", "details"}`` payload and exit code for any error the CLI reports."""
    cyclopts_errors = sys.modules.get("cyclopts.exceptions")  # an error can only be a cyclopts one if cyclopts is loaded
    if cyclopts_errors is not None and isinstance(exc, cyclopts_errors.CycloptsError):
        return {"code": "invalid_input", "message": str(exc).strip(), "hint": "see --help for the options"}, EXIT_USAGE
    if hasattr(exc, "to_dict") and hasattr(exc, "exit_code"):  # FeaError or CliUsageError
        return exc.to_dict(), int(exc.exit_code)
    if type(exc).__name__ == "ValidationError" and type(exc).__module__.startswith("pydantic"):
        err = input_error_from_validation(exc)
        return err.to_dict(), err.exit_code
    return {"code": "internal_error", "message": f"{type(exc).__name__}: {exc}"}, EXIT_ERROR


def report_error(g: Globals, exc: BaseException, keys: Iterable[str] = ()) -> int:
    """Print an error (readable text on standard error; ``{"error": ...}`` on standard output for JSON) and return its exit code.

    The hint names commands, and the arguments ``keys`` of the command that ran, as they are typed here.
    """
    payload, code = _error_parts(exc)
    if payload.get("hint"):
        payload = {**payload, "hint": cli_words(str(payload["hint"]), _command_names(), frozenset(keys), hint=True)}
    lines = [f"error [{payload.get('code')}]: {payload.get('message')}"]
    if payload.get("hint"):
        lines.append(f"hint: {payload['hint']}")
    if payload.get("code") == "internal_error" and os.environ.get(ENV_DEBUG):
        import traceback

        lines.append("".join(traceback.format_exception(exc)).rstrip())
    _write(sys.stderr, "\n".join(lines))
    if g.fmt == "json" and not isinstance(exc, OutputLost):
        try:
            _write_output(_json_text({"error": payload}))
        except OutputLost:
            log.debug("nobody reads the error on standard output")  # it is on standard error already
    return code


def _place(path: str, key: str, flags: Mapping[str, str]) -> str:
    """How a hint names a field: ``--size``, or ``'loads[0].vector[2]' in --add``; its path when it has no option."""
    flag = flags.get(key)
    if flag is None:
        return f"'{path}'" if path else "the value"
    inside = path[len(key):].lstrip(".")
    return f"'{inside}' in {flag}" if inside else flag


def input_error_from_validation(exc: Any, *, model: Any = None, command: str | None = None, flags: Mapping[str, str] | None = None) -> Any:
    """Turn a pydantic ``ValidationError`` into an ``InputError`` (or ``UnitError``) with field paths and a hint.

    ``model`` is the input model (it knows the unit of a nested field), ``flags`` the option of each argument.
    """
    from fea.core.errors import FeaError, InputError, UnitError
    from fea.engine import problems
    from fea.engine.registry import NOT_FINITE, bound_on_non_finite
    from fea.interfaces.problems import unit_hint as hint_for_unit

    parts: list[str] = []
    details: list[dict[str, Any]] = []
    missing: list[str] = []
    unit_hint: str | None = None
    is_unit = False
    flags = flags or {}
    for e in exc.errors(include_url=False):
        loc = list(e.get("loc", ()))
        where = problems.plain_path(model, loc) or "input"
        cause = (e.get("ctx") or {}).get("error")
        message = cause.message if isinstance(cause, FeaError) else e.get("msg", "invalid value").removeprefix("Value error, ")
        message = problems.explain(model, loc, e.get("type", ""), message)
        kind = e.get("type", "")
        if bound_on_non_finite(e):  # as the engine says it: 'nan' is the fault, not the bound it fails
            kind, message = "finite_number", NOT_FINITE
        if isinstance(cause, UnitError):
            is_unit = True
            unit_hint = unit_hint or cause.hint or hint_for_unit(model, loc, message, _place(where, str(loc[0]) if loc else "", flags))
        if e.get("type") == "missing" and len(loc) == 1 and loc[0] in flags:
            missing.append(flags[loc[0]])
        parts.append(f"{where}: {message}")
        details.append({"loc": [str(p) for p in loc], "type": kind, "message": message})
    if is_unit:
        return UnitError("; ".join(parts), hint=unit_hint, details={"errors": details})
    hint = f"see `fea schema {command or '<command>'}` for the input schema"
    nested = next((d["loc"][0] for d in details if len(d["loc"]) > 1), None)  # the argument whose inside is wrong
    if nested and command and has_fields(command, nested, (schema := model.model_json_schema()).get("properties", {}).get(nested, {}), schema.get("$defs", {})):
        hint = f"`fea schema {command} {nested}` explains the fields of {flags.get(nested, nested)}"
    if missing and command:
        hint = f"give {' and '.join(missing)}; `{cli_path(command)} --help` shows every option"
    return InputError("; ".join(parts) or "invalid input", hint=hint, details={"errors": details})


# ------------------------------------------------------------ the CLI wrapper
def _cli_function(name: str, params: list[inspect.Parameter], body: Callable[[Globals, dict[str, Any]], int],
                  *, reserved: Iterable[str] = (), show_globals: bool = False, keys: Iterable[str] = ()) -> Callable[..., int]:
    """A function cyclopts can parse: ``params`` plus the global options, calling ``body(globals, values)``.

    The global options are accepted after the command name too, but listed only in ``fea --help``.
    A command field with the same flag as a global option wins; the global then goes before the command name.
    ``keys`` are the command's argument names, which the hint of an error may name (see ``report_error``).
    """
    taken = set(reserved)
    gopts = [o for o in GLOBAL_OPTIONS if o.flag not in taken and f"--no-{o.flag[2:]}" not in taken]
    sig = inspect.Signature([*params, *(_global_parameter(o, show_globals) for o in gopts)])

    def command(*args: Any, **kwargs: Any) -> int:
        values = dict(sig.bind_partial(*args, **kwargs).arguments)
        trailing = {o.attr: values.pop(o.pname, None) for o in gopts}
        try:
            g = resolve_globals(trailing)
        except CliUsageError as exc:
            return report_error(resolve_globals({"output": trailing.get("output")}), exc)
        try:
            return body(g, values)
        except KeyboardInterrupt:
            return report_error(g, CliInterrupted())
        except Exception as exc:  # noqa: BLE001 - every error becomes a readable message and an exit code
            return report_error(g, exc, keys)

    command.__signature__ = sig  # type: ignore[attr-defined]
    command.__name__ = command.__qualname__ = name.replace(".", "_").replace("-", "_")
    command.__doc__ = None
    return command


# --------------------------------------------------- schema -> CLI parameters
@dataclass(frozen=True)
class _Opt:
    """One input field as a CLI parameter."""

    pname: str  # Python parameter name in the generated signature
    key: str  # property name in the input JSON
    flag: str  # long option
    kind: str  # string, int, number, bool, quantity, enum, json
    example: str = ""  # for json: a value in the form every shell passes on
    is_path: bool = False  # a file or folder: a relative one is made absolute
    choices: tuple[Any, ...] = ()  # for enum
    positional: bool = False  # it is also filled by a value without its option


_METAVAR = {"string": "TEXT", "int": "INT", "number": "NUMBER", "quantity": "QUANTITY", "json": JSON_METAVAR}
#: Text fields whose option also takes "@file", as the JSON options do: text too long, or too full of quotes, for a command line.
TEXT_FROM_FILE = frozenset({"sql"})
TEXT_FILE_METAVAR = "TEXT|@FILE"


def _is_path(key: str, prop: Mapping[str, Any], kind: str) -> bool:
    """True for a text field that holds a path: by its name (``path``, ``file_path``) or the schema's format."""
    return kind == "string" and (key == "path" or key.endswith("_path") or str(prop.get("format", "")).endswith("path"))


def _field_help(prop: Mapping[str, Any], kind: str, required: bool, is_path: bool) -> str:
    text = str(prop.get("description") or prop.get("title") or "").strip()
    if kind == "json":
        shape = prop.get("type") if isinstance(prop.get("type"), str) else "value"
        text += f" JSON {shape}." if text else f"JSON {shape}."
    elif kind == "quantity" and "unit" not in text:
        text += " Text with units; a bare number is SI."
    elif is_path:
        text += " Here a relative path counts from the current folder."
    if required:
        text += " [required]"
    elif prop.get("default") is not None:
        default = prop["default"]
        text += f" [default: {default if isinstance(default, str) else json.dumps(default)}]"
    return text.strip()


@dataclass
class _Plan:
    """The generated parameters of one registry command."""

    params: list[inspect.Parameter]
    opts: dict[str, _Opt]  # pname -> option
    json_pname: str
    json_flag: str
    flags: set[str] = field(default_factory=set)

    @property
    def json_examples(self) -> dict[str, str]:
        """Every option that takes JSON, with an example of its value."""
        return {**{o.flag: o.example for o in self.opts.values() if o.kind == "json"}, self.json_flag: "{'name': 'value'}"}


def _free_flag(candidates: Sequence[str], taken: set[str], *, negative: bool = False) -> str:
    """The first of ``candidates``, then of the last one numbered, that no other option uses (nor its ``--no-`` form)."""
    numbered = (f"{candidates[-1]}-{n}" for n in itertools.count(2))
    for flag in itertools.chain(candidates, numbered):
        if flag != "--" and flag not in taken and not (negative and f"--no-{flag[2:]}" in taken):
            return flag
    raise AssertionError("unreachable: the numbered names do not end")


def plan_parameters(input_schema: Mapping[str, Any], command: str | None = None, *, by_place: Iterable[str] = ()) -> _Plan:
    """CLI parameters for an input JSON schema: options, flags, positional arguments and ``--json``.

    A field whose option name is taken by an earlier field gets ``--field-<name>``. With ``command`` (the command's name),
    the help of an option that takes an object says which line explains its fields. A required field is taken by place;
    so is a field named in ``by_place``, which may be left out (``fea results fields`` with or without a result).
    """
    from cyclopts import Parameter, default_name_transform

    defs = input_schema.get("$defs", {})
    input_schema = deref(input_schema, defs)  # a recursive model is a reference at the root
    required = set(input_schema.get("required", ()))
    placed = required | set(by_place)
    positional: list[inspect.Parameter] = []
    keyword_only: list[inspect.Parameter] = []
    opts: dict[str, _Opt] = {}
    flags: set[str] = set()
    for i, (key, raw) in enumerate(input_schema.get("properties", {}).items()):
        prop = deref(raw, defs)
        kind, choices = schema_kind(raw, defs)
        name = default_name_transform(key)
        flag = _free_flag([f"--{name}", f"--field-{name}" if name else f"--field-{i}"], flags | _RESERVED_FLAGS, negative=kind == "bool")
        pname = key if key.isidentifier() and not keyword.iskeyword(key) and not key.startswith("fea_") else f"fea_f{i}"
        is_req = key in required
        is_pos = key in placed and kind in _POSITIONAL_KINDS
        if kind == "bool":
            hint: Any = bool
        elif kind == "enum":
            hint = Literal.__getitem__(choices)
        else:
            hint = str
        explicit = None if default_name_transform(pname) == flag[2:] else flag
        is_path = _is_path(key, prop, kind)
        help_text = _field_help(prop, kind, is_req, is_path)
        if command and kind == "json" and has_fields(command, key, raw, defs):
            help_text += f" `fea schema {command} {key}` explains its fields."
        if key in TEXT_FROM_FILE:
            help_text += ' Or "@path" of a file that holds it.'
        cparam = Parameter(name=explicit, help=help_text, metavar=TEXT_FILE_METAVAR if key in TEXT_FROM_FILE else _METAVAR.get(kind),
                           negative=None if kind == "bool" else (), allow_leading_hyphen=kind in ("number", "quantity", "int", "json"))
        param = inspect.Parameter(pname, inspect.Parameter.POSITIONAL_OR_KEYWORD if is_pos else inspect.Parameter.KEYWORD_ONLY,
                                  default=None, annotation=Annotated[hint | None, cparam])
        (positional if is_pos else keyword_only).append(param)
        example = cli_json.example(str(prop.get("description") or ""), str(prop.get("type"))) if kind == "json" else ""
        opts[pname] = _Opt(pname=pname, key=key, flag=flag, kind=kind, example=example, is_path=is_path, choices=choices, positional=is_pos)
        flags.add(flag)
        if kind == "bool":
            flags.add("--no-" + flag[2:])
    json_flag = _free_flag([JSON_FLAG, "--input-json", "--whole-input-json"], flags)
    json_param = inspect.Parameter(
        "fea_json", inspect.Parameter.KEYWORD_ONLY, default=None,
        annotation=Annotated[str | None, Parameter(
            name=json_flag, metavar=JSON_METAVAR, allow_leading_hyphen=True,
            help="The whole input as one JSON object: text, \"@path\" of a file, or - for standard input. Options given as well override its fields.")],
    )
    flags.add(json_flag)
    return _Plan(params=[*positional, *keyword_only, json_param], opts=opts, json_pname="fea_json", json_flag=json_flag, flags=flags)


def _lost_quotes(flag: str, value: str, example: str) -> Any:
    """The error for a JSON option whose text came without its double quotes: why, and what to type instead."""
    from fea.core.errors import InputError

    tokens = _TOKENS.get()
    at = next((i for i, t in enumerate(tokens) if t.partition("=")[0] == flag), None)
    pieces = [value] if at is None else [value, *tokens[at + (1 if "=" in tokens[at] else 2):]]
    form = cli_json.working_form(cli_json.rejoin(pieces), example)
    return InputError(f"{flag}: the double quotes in its JSON text are gone. Windows PowerShell 5.1 and cmd remove them on the way to a program, "
                      "and then split the text at its spaces",
                      hint=f"write it with single quotes inside double ones: {flag} \"{form}\"; or keep the JSON in a file: {flag} \"@input.json\"")


def _read_json(flag: str, text: str, example: str) -> Any:
    """The value of a JSON option: JSON text, ``@file`` or ``-``; an ``InputError`` says what is wrong and shows a form that works."""
    from fea.core.errors import InputError

    try:
        source, content = cli_json.read(text)
    except OSError as exc:
        raise InputError(f"{flag}: cannot read {'standard input' if text == '-' else text[1:]}: {exc.strerror or exc}") from exc
    try:
        return cli_json.loads(content)
    except UnicodeDecodeError as exc:
        raise InputError(f"{flag}: {source} is not UTF-8 text ({exc.reason} at byte {exc.start})", hint="save or pipe the JSON as UTF-8") from exc
    except (ValueError, RecursionError) as exc:
        if isinstance(content, str) and cli_json.stripped(content):
            raise _lost_quotes(flag, content, example) from exc
        raise InputError(f"{flag}: {source} is not valid JSON ({exc})",
                         hint=f"write it like {flag} \"{example}\", or keep the JSON in a file: {flag} \"@input.json\"") from exc


def _read_text(flag: str, text: str) -> str:
    """The value of a text option given as ``@file``: what the file holds (UTF-8, or the UTF-16 Windows PowerShell writes)."""
    from fea.core.errors import InputError

    try:
        content = cli_json.read(text)[1]
    except OSError as exc:
        raise InputError(f"{flag}: cannot read {text[1:]}: {exc.strerror or exc}") from exc
    try:
        return content.decode(json.detect_encoding(content)) if isinstance(content, bytes) else content
    except UnicodeDecodeError as exc:
        raise InputError(f"{flag}: {text[1:]} is not UTF-8 text ({exc.reason} at byte {exc.start})", hint="save the file as UTF-8") from exc


def collect_input(plan: _Plan, values: Mapping[str, Any]) -> dict[str, Any]:
    """The command's input as a JSON-ready dict: ``--json`` first, then every option that was given. File paths are absolute."""
    from fea.core.errors import InputError

    given = [(plan.opts[p], v) for p, v in values.items() if p in plan.opts and v is not None]
    given.sort(key=lambda item: item[0].kind != "json")  # these first: pieces of a JSON text that a shell split fill other options
    raw_json = values.get(plan.json_pname)
    from_stdin = [flag for flag, v in [(plan.json_flag, raw_json), *((o.flag, v) for o, v in given if o.kind == "json")] if v == "-"]
    if len(from_stdin) > 1:
        raise InputError(f"only one option can read standard input, not {' and '.join(from_stdin)}", hint="keep the others in files: \"@input.json\"")
    data = _read_json(plan.json_flag, raw_json, "{'name': 'value'}") if raw_json is not None else {}
    if not isinstance(data, dict):
        raise InputError(f"{plan.json_flag}: the input must be a JSON object, not {type(data).__name__}")
    for opt, value in given:
        if opt.kind == "json":
            value = _read_json(opt.flag, value, opt.example)
        elif opt.kind == "int":
            try:
                value = int(value.strip())
            except ValueError:
                raise InputError(f"{opt.flag} expects a whole number, not '{value}'") from None
        elif opt.kind == "number":
            try:
                value = float(value.strip())
            except ValueError:
                raise InputError(f"{opt.flag} expects a plain number, not '{value}'") from None
            if not math.isfinite(value):
                raise InputError(f"{opt.flag} expects a finite number")
        elif opt.key in TEXT_FROM_FILE and value.startswith("@"):
            value = _read_text(opt.flag, value)
        data[opt.key] = value
    for opt in plan.opts.values():
        path = data.get(opt.key)
        if opt.is_path and isinstance(path, str) and path.strip():
            data[opt.key] = os.path.abspath(os.path.expanduser(path))  # the engine runs in another folder
    return data


# -------------------------------------------------------- command execution
def open_engine(g: Globals) -> Any:
    """The engine this invocation talks to: an in-process ``LocalEngine`` with --local, else an HTTP client."""
    if g.local:
        from fea.core.config import settings
        from fea.core.workspace import Workspace
        from fea.engine.local import LocalEngine

        return LocalEngine(Workspace(os.environ.get("FEA_WORKSPACE") or settings().workspace))
    from fea.interfaces.client import connect

    return connect(g.url, g.token_file)


def _record(job: Any) -> dict[str, Any]:
    data = job.model_dump(mode="json")
    if not data.get("events"):
        data.pop("events", None)
    return data


def _show_event(g: Globals, job_id: str, event: Any) -> None:
    if event.kind == "progress":
        pct = "  ?%" if event.fraction is None else f"{100 * event.fraction:3.0f}%"
        note(g, f"[{job_id}] {pct} {event.message}".rstrip())
    elif event.kind == "state":
        note(g, f"[{job_id}] {event.message}")
    elif event.message:
        note(g, f"[{job_id}] {event.message}")


class _Progress:
    """Shows a job's new events on standard error. Failing to get them never costs the job's result."""

    def __init__(self, engine: Any, job_id: str, g: Globals, after: int):
        self.engine, self.job_id, self.g, self.seq = engine, job_id, g, after
        self.reported = False

    def show(self) -> None:
        if self.g.quiet:
            return
        try:
            for event in self.engine.events(self.job_id, after=self.seq):
                self.seq = max(self.seq, event.seq)
                _show_event(self.g, self.job_id, event)
        except Exception as exc:  # noqa: BLE001 - the job and its result do not depend on this
            if not self.reported:
                note(self.g, f"[{self.job_id}] progress is not available: {getattr(exc, 'message', exc)}")
            self.reported = True


def follow_job(engine: Any, job_id: str, g: Globals, *, after: int = 0) -> Any:
    """Wait for a job, showing its events on standard error. Ctrl+C asks the engine to cancel it, then exits 130."""
    from fea.core.errors import FeaError

    deadline = None if g.timeout is None else time.monotonic() + g.timeout
    has_deadline = hasattr(engine, "deadline")  # an EngineClient also gives up on an unanswered request then
    if has_deadline:
        engine.deadline = deadline
    progress = _Progress(engine, job_id, g, after)
    state = None
    try:
        while True:
            pause = PROGRESS_POLL_S if deadline is None else max(0.0, min(PROGRESS_POLL_S, deadline - time.monotonic()))
            try:
                job = engine.wait(job_id, timeout=pause)
            except FeaError as exc:
                if exc.code != "engine_timeout" or deadline is None or time.monotonic() < deadline:
                    raise
                raise _wait_timeout(job_id, state, g, answered=False) from exc
            state = job.state
            progress.show()
            if job.done:
                return job
            if deadline is not None and time.monotonic() >= deadline:
                if g.local:
                    engine.cancel(job_id)
                    job = engine.wait(job_id, timeout=CANCEL_CONFIRM_S)
                    if job.done and job.state != "cancelled":
                        return job  # it ended by itself in that moment, so there is an outcome to report
                raise _wait_timeout(job_id, job.state, g)
    except KeyboardInterrupt:
        if has_deadline:
            engine.deadline = None
        state = _cancel_on_interrupt(engine, job_id, g)
        raise CliInterrupted(f"interrupted; asked the engine to cancel job {job_id}", {"job_id": job_id, "state": state}) from None
    finally:
        if has_deadline:
            engine.deadline = None


def _wait_timeout(job_id: str, state: str | None, g: Globals, *, answered: bool = True) -> Any:
    """The error for a --timeout that passed: the last state seen and what becomes of the job."""
    from fea.core.errors import FeaError

    if not g.local:
        fate = "it keeps running" if answered else "the engine did not answer in time, and the job was not stopped"
        fate += f"; follow it with `fea job wait {job_id}`"
    elif state == "cancelled":
        fate = "it was cancelled, because a --local job cannot outlive this process"
    else:
        fate = (f"it was asked to stop but was still {state} after {CANCEL_CONFIRM_S:g} s more; "
                "it ends with this process, because a --local job cannot outlive it")
    err = FeaError(f"job {job_id} did not finish within {g.timeout:g} s; {fate}", code="wait_timeout",
                   details={"job_id": job_id, "state": state or "unknown"})
    err.exit_code = EXIT_TIMEOUT
    return err


def _cancel_on_interrupt(engine: Any, job_id: str, g: Globals) -> str:
    """Ask the engine to cancel ``job_id`` and wait briefly for it to stop; returns the last state seen."""
    note(g, f"[{job_id}] interrupted: asking the engine to cancel the job")
    try:
        state = engine.cancel(job_id).state
        state = engine.wait(job_id, timeout=CANCEL_CONFIRM_S).state
        note(g, f"[{job_id}] {state}")
    except KeyboardInterrupt:
        note(g, f"[{job_id}] not waiting for the cancellation to finish")
        state = "cancel requested"
    except Exception as exc:  # noqa: BLE001 - the engine may be gone; exiting is still right
        note(g, f"[{job_id}] could not confirm the cancellation: {exc}")
        state = "unknown"
    return state


def job_outcome_error(job: Any) -> Any:
    """The error a finished, unsuccessful job stands for (None when it succeeded)."""
    from fea.core.errors import FeaError, JobCancelled
    from fea.interfaces.client import error_from_dict

    if job.state == "succeeded":
        return None
    if job.state == "failed":
        return error_from_dict(job.error or {"code": "fea_error", "message": f"job {job.id} failed"})
    if job.state == "cancelled":
        return JobCancelled(f"job {job.id} was cancelled")
    return FeaError(f"job {job.id} ended {job.state}", code=f"job_{job.state}",
                    hint="the engine stopped while the job ran; submit it again" if job.state == "interrupted" else None)


def validate_input(spec: Any, args: dict[str, Any], flags: Mapping[str, str] | None = None) -> None:
    """Check ``args`` against the command's input model here, so mistakes exit 2 before reaching the engine."""
    from pydantic import ValidationError

    try:
        spec.input_model.model_validate(args)
    except ValidationError as exc:
        raise input_error_from_validation(exc, model=spec.input_model, command=spec.name, flags=flags) from exc


def _close_engine(engine: Any) -> None:
    """Close the engine. The command's outcome stands even if that fails: a second JSON document would break the reader."""
    try:
        engine.close()
    except Exception as exc:  # noqa: BLE001 - reported, not raised over the command's own result or error
        _write(sys.stderr, f"warning: closing the engine failed: {type(exc).__name__}: {exc}")


#: Options of every command that runs as a job: the option, its unit, and the keyword of ``Engine.submit`` it fills.
JOB_LIMIT_OPTIONS: tuple[tuple[_GlobalOpt, str], ...] = (
    (_GlobalOpt("job_time_limit", "--job-time-limit", float, "Stop the job when it has run this many seconds, not counting the queue. "
                "0: no limit. Default: the machine's setting. Not with --local.", "SECONDS"), "time_limit_s"),
    (_GlobalOpt("job_memory_limit", "--job-memory-limit", float, "Stop the job when all its processes together need more memory than this. "
                "0: no limit. Default: the machine's setting. Not with --local.", "GB"), "memory_limit_gb"),
)


def _job_limits(values: dict[str, Any], options: Iterable[tuple[_GlobalOpt, str]]) -> dict[str, float]:
    """Take the job limits out of the values of a command line; the keywords for ``Engine.submit``, only those that were given."""
    found = {}
    for opt, key in options:
        value = values.pop(opt.pname, None)
        if value is not None:
            if not math.isfinite(value) or value < 0:
                raise CliUsageError(f"{opt.flag} must be zero (no limit) or a positive number, not {value:g}")
            found[key] = value
    return found


def run_command(spec: Any, args: dict[str, Any], g: Globals, flags: Mapping[str, str] | None = None, limits: Mapping[str, float] | None = None) -> int:
    """Run one registry command through the engine and print its output; returns the exit code. ``flags``: see ``input_error_from_validation``;
    ``limits``: see ``_job_limits``."""
    from fea.core.errors import InputError
    from fea.engine.local import to_jsonable

    validate_input(spec, args, flags)
    if spec.long_running and not g.wait and g.local:
        raise InputError("--no-wait needs the running engine: a --local job lives only as long as this process",
                         hint="drop --local (start the engine with `fea serve`), or drop --no-wait")
    engine = open_engine(g)
    try:
        if not spec.long_running:
            emit_output(g, spec, to_jsonable(engine.call(spec.name, args)))
            return EXIT_OK
        job = engine.submit(spec.name, args, **(limits or {}))
        if not g.wait:
            emit(g, _record(job))
            note(g, f"job {job.id} queued; follow it with `fea job wait {job.id}`")
            return EXIT_OK
        job = follow_job(engine, job.id, g)
        error = job_outcome_error(job)
        if error is not None:
            raise error
        emit_output(g, spec, job.result)
        return EXIT_OK
    finally:
        _close_engine(engine)


# ---------------------------------------------------------- registry access
_LOAD_ERRORS: dict[str, str] = {}
_LOADED = False


def extra_command_modules() -> list[str]:
    """Modules named in ``FEA_EXTRA_COMMAND_MODULES`` (for private or test commands)."""
    return [m.strip() for m in os.environ.get(ENV_EXTRA_MODULES, "").replace(os.pathsep, ",").split(",") if m.strip()]


def load_commands_tolerant() -> dict[str, str]:
    """Import every command module like ``registry.load_commands``, but keep going past a broken one.

    Returns the modules that failed, with the error, for ``fea commands --debug``.
    """
    global _LOADED
    if _LOADED:
        return dict(_LOAD_ERRORS)
    import pkgutil

    import fea.commands as pkg

    names = [f"{pkg.__name__}.{m.name}" for m in pkgutil.iter_modules(pkg.__path__)] + extra_command_modules()
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - one broken module must not take the CLI down
            _LOAD_ERRORS[name] = f"{type(exc).__name__}: {exc}"
            log.warning("command module %s failed to import: %s", name, exc)
    _LOADED = True
    return dict(_LOAD_ERRORS)


def _registry() -> dict[str, Any]:
    load_commands_tolerant()
    from fea.engine.registry import REGISTRY

    return REGISTRY


@dataclass(frozen=True)
class IndexEntry:
    """A command found by reading the command modules' source, without importing them."""

    name: str
    summary: str
    long_running: bool = False
    module: str = ""


def _module_files() -> list[tuple[str, Path]]:
    files: list[tuple[str, Path]] = []
    spec = importlib.util.find_spec("fea.commands")
    for folder in (spec.submodule_search_locations or []) if spec else []:
        for path in sorted(Path(folder).glob("*.py")):
            if path.stem != "__init__":
                files.append((f"fea.commands.{path.stem}", path))
    for name in extra_command_modules():
        try:
            mod_spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            mod_spec = None
        if mod_spec is None or not mod_spec.origin or not mod_spec.origin.endswith(".py"):
            return []  # cannot read it without importing: no static index
        files.append((name, Path(mod_spec.origin)))
    return files


def static_index() -> list[IndexEntry] | None:
    """Commands named in ``@command("...", summary="...")`` calls of the command modules, read with ``ast``.

    Used only for ``fea --help`` and group help, so they need no NumPy, GPU or CAD imports. Returns
    None when a module registers a command in a way this cannot read; the caller then imports.
    """
    entries: list[IndexEntry] = []
    files = _module_files()
    if not files and extra_command_modules():
        return None
    for module, path in files:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, SyntaxError, ValueError):
            entries.append(IndexEntry(name="", summary="", module=module))  # a broken module still shows in --debug
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            fname = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
            kws = {k.arg: k.value for k in node.keywords if k.arg}
            if fname != "command" or "input" not in kws or "summary" not in kws:
                continue
            name_node = node.args[0] if node.args else kws.get("name")
            if not (isinstance(name_node, ast.Constant) and isinstance(name_node.value, str)):
                return None
            summary = kws["summary"]
            lr = kws.get("long_running")
            entries.append(IndexEntry(
                name=name_node.value,
                summary=summary.value if isinstance(summary, ast.Constant) and isinstance(summary.value, str) else "",
                long_running=isinstance(lr, ast.Constant) and lr.value is True,
                module=module,
            ))
    return [e for e in entries if e.name]


# ------------------------------------------------------------------ the app
_LAZY: dict[str, Callable[[], Callable[..., int]]] = {}


def __getattr__(attr: str) -> Any:
    """Resolve a lazily registered command: cyclopts imports ``fea.interfaces.cli:<attr>`` only when it is used."""
    factory = _LAZY.get(attr)
    if factory is None:
        raise AttributeError(f"module {__name__!r} has no attribute {attr!r}")
    return factory()


def _lazy(factory: Callable[[], Callable[..., int]]) -> str:
    attr = f"{_LAZY_PREFIX}{len(_LAZY)}"
    _LAZY[attr] = factory
    return f"{__name__}:{attr}"


def cli_segment(segment: str) -> str:
    """How one dotted-name segment is written on the command line (``from_geometry`` -> ``from-geometry``)."""
    return segment.replace("_", "-")


def cli_path(name: str) -> str:
    """The command line for a registry name (``geometry.import`` -> ``fea geometry import``)."""
    return "fea " + " ".join(cli_segment(s) for s in name.split("."))


def schema_pair(spec: Any) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The input (validation) and output (serialization) JSON schemas the CLI is generated from and ``fea schema`` prints.

    The input schema is the registry's (``input_schema``): ``required`` names what the command cannot do without.
    """
    from fea.engine.registry import input_schema

    out = spec.output_model.model_json_schema(mode="serialization") if spec.output_model is not None else None
    return input_schema(spec.input_model), out


def schema_fingerprint(input_schema: Mapping[str, Any], output_schema: Mapping[str, Any] | None) -> str:
    """sha256 of the canonical JSON (sorted keys, no spaces) of ``{"input": ..., "output": ...}``."""
    doc = json.dumps({"input": input_schema, "output": output_schema}, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(doc.encode("utf-8")).hexdigest()


def _leaf_help(name: str, summary: str, description: str, long_running: bool) -> str:
    text = summary.strip() or name
    if description and description.strip() != text:
        text += "\n\n" + description.strip()
    if long_running:
        text += ("\n\nRuns as a job: waits for the result by default, with progress on standard error. "
                 "--no-wait prints the job record and returns at once.")
    text += (f"\n\nPrints the command's output, as JSON unless standard output is a terminal (--output json|text decides); "
             f"`fea schema {name}` shows the input and output schemas.")
    return text


def registry_command_function(spec: Any) -> Callable[..., int]:
    """The cyclopts-facing function for one registry command (parameters generated from its input schema)."""
    input_schema, _ = schema_pair(spec)
    # what the model itself lists as required is taken by place, also where the command runs without it
    plan = plan_parameters(input_schema, spec.name, by_place=spec.input_model.model_json_schema().get("required", ()))

    options = [(opt, key) for opt, key in JOB_LIMIT_OPTIONS if spec.long_running and opt.flag not in plan.flags]

    def body(g: Globals, values: dict[str, Any]) -> int:
        limits = _job_limits(values, options)
        return run_command(spec, collect_input(plan, values), g, {o.key: o.flag for o in plan.opts.values()}, limits)

    command = _cli_function(spec.name, [*plan.params, *(_global_parameter(opt, True) for opt, _ in options)], body, reserved=plan.flags, keys=[o.key for o in plan.opts.values()])
    command.plan = plan  # type: ignore[attr-defined] - for ``run``, when the line cannot be parsed
    return command


def _missing_command_function(name: str) -> Callable[..., int]:
    def body(g: Globals, values: dict[str, Any]) -> int:
        from fea.core.errors import ToolMissingError

        raise ToolMissingError(f"command '{name}' is not available: its module failed to import",
                               code="command_unavailable", hint="see `fea commands --debug`")

    return _cli_function(name, [], body)


def _load_one(entry: IndexEntry) -> Any:
    """Import only the module of one indexed command (and the extra modules, which only this knows about, for commands
    that list the others); its spec, or None when that does not register it."""
    for module in dict.fromkeys([entry.module, *extra_command_modules()]):
        try:
            importlib.import_module(module)
        except Exception as exc:  # noqa: BLE001 - the caller then loads everything, which reports the module
            log.debug("command module %s failed to import: %s", module, exc)
            return None
    from fea.engine.registry import REGISTRY

    return REGISTRY.get(entry.name)


def _registry_leaf(name: str) -> Callable[..., int]:
    spec = _registry().get(name)
    return registry_command_function(spec) if spec is not None else _missing_command_function(name)


def help_console() -> Any:
    """A console for help text: rich's own on a terminal; unwrapped plain lines for a pipe (an AI client reads those)."""
    if getattr(sys.stdout, "isatty", lambda: False)():
        return None
    from rich.console import Console

    return Console(width=PIPE_HELP_WIDTH, no_color=True, highlight=False, emoji=False, soft_wrap=True)


def _make_root() -> App:
    from cyclopts import App

    tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
    from fea import __version__

    return App(
        name="fea", help=ROOT_HELP, version=__version__, help_format="plaintext",
        help_formatter=None if tty else "plain", result_action="return_value", print_error=False,
        exit_on_error=False, suppress_keyboard_interrupt=False,
    )


def _group(parent: App, segment: str) -> App:
    from cyclopts import App

    if segment in parent:
        return parent[segment]
    sub = App(name=segment)
    parent.command(sub)
    return sub


def assemble_app(leaves: Iterable[tuple[str, str, str, Callable[[], Callable[..., int]]]],
                 *, get_specs: Callable[[], Mapping[str, Any]], load_errors: Callable[[], Mapping[str, str]]) -> tuple[App, dict[str, str]]:
    """Build the app: built-in commands, one lazily resolved sub-command per ``(name, help, summary, factory)``, then ``ALIASES``.

    Returns the app and the registry commands that could not be placed (name -> reason).
    """
    app = _make_root()
    skipped: dict[str, str] = {}
    _add_builtins(app, get_specs, load_errors)
    children: dict[int, list[str]] = {}
    groups: dict[int, App] = {}
    leaves = sorted(leaves, key=lambda x: x[0])
    for name, help_text, _summary, factory in leaves:
        segments = [cli_segment(s) for s in name.split(".")]
        if not all(segments) or (segments[0] in BUILTINS and segments[0] != "job") or segments[0].startswith("-"):
            skipped[name] = "its name collides with a built-in command"
            continue
        parent = app
        for seg in segments[:-1]:
            child = _group(parent, seg)
            if seg not in children.setdefault(id(parent), []):
                children[id(parent)].append(seg)
            parent = child
            groups[id(parent)] = parent
        leaf = segments[-1]
        if leaf in parent:
            existing = parent[leaf]
            if existing.default_command is not None:
                skipped[name] = f"'{' '.join(segments)}' is already taken"
                continue
            existing.default(factory())  # a name that is both a group and a command: resolve it now
            existing.help = help_text
        else:
            parent.command(_lazy(factory), name=leaf, help=help_text)
        if leaf not in children.setdefault(id(parent), []):
            children[id(parent)].append(leaf)
    for key, sub in groups.items():
        if sub.default_command is None and children.get(key) and sub.name[0] != "job":
            sub.help = f"Commands: {', '.join(sorted(children[key]))}."
    targets = {name: (help_text, factory) for name, help_text, _summary, factory in leaves}
    for alias, target in ALIASES.items():
        if target in targets and alias not in app:
            help_text, factory = targets[target]
            app.command(_lazy(factory), name=alias, help=f"{help_text}\n\nShort for `{cli_path(target)}`.")
    return app, skipped


def build_app(commands: Mapping[str, Any] | None = None, *, load_errors: Mapping[str, str] | None = None) -> App:
    """The ``fea`` cyclopts app generated from ``commands`` (default: the registry as it is now)."""
    if commands is None:
        from fea.engine.registry import REGISTRY

        commands = REGISTRY
    specs = dict(commands)
    errors = dict(load_errors if load_errors is not None else _LOAD_ERRORS)

    def factory_for(spec: Any) -> Callable[[], Callable[..., int]]:
        return lambda: registry_command_function(spec)

    leaves = [(s.name, _leaf_help(s.name, s.summary, s.description, s.long_running), s.summary, factory_for(s)) for s in specs.values()]
    app, skipped = assemble_app(leaves, get_specs=lambda: specs, load_errors=lambda: errors)
    errors.update({name: f"not on the command line: {why}" for name, why in skipped.items()})
    return app


def build_index_app(index: Sequence[IndexEntry]) -> App:
    """An app from the static index: help without importing any command module; commands load when used."""

    def factory_for(name: str) -> Callable[[], Callable[..., int]]:
        return lambda: _registry_leaf(name)

    leaves = [(e.name, _leaf_help(e.name, e.summary, "", e.long_running), e.summary, factory_for(e.name)) for e in index]
    app, _ = assemble_app(leaves, get_specs=_registry, load_errors=load_commands_tolerant)
    return app


def _full_app() -> App:
    errors = load_commands_tolerant()
    return build_app(load_errors=errors)


def app_for(tokens: Sequence[str], index: Sequence[IndexEntry] | None) -> App:
    """The app for one command line, with only the command modules it needs imported.

    Help on the root or a group, ``stop`` and ``job ...`` need none (``mcp-stdio`` loads them itself) and a registry
    command needs its own; ``serve`` (which serves every command), ``commands``, ``schema``, a mistyped name or an
    unreadable index load them all.
    """
    if index is None:
        return _full_app()
    if help_only(tokens, index) or tokens[0] in ("job", "stop", "mcp-headers", "mcp-stdio"):
        return build_index_app(index)
    entries = {tuple(cli_segment(s) for s in e.name.split(".")): e for e in index}
    for alias, target in ALIASES.items():
        entry = entries.get(tuple(cli_segment(s) for s in target.split(".")))
        if entry is not None and not any(path[0] == alias for path in entries):
            entries[(alias,)] = entry
    chosen = next((entries[tuple(tokens[:n])] for n in range(len(tokens), 0, -1) if tuple(tokens[:n]) in entries), None)
    spec = _load_one(chosen) if chosen is not None else None
    if spec is None:
        return _full_app()

    def leaf(entry: IndexEntry) -> tuple[str, str, str, Callable[[], Callable[..., int]]]:
        if entry.name == spec.name:
            help_text = _leaf_help(spec.name, spec.summary, spec.description, spec.long_running)
            return spec.name, help_text, spec.summary, lambda: registry_command_function(spec)
        return entry.name, _leaf_help(entry.name, entry.summary, "", entry.long_running), entry.summary, lambda: _registry_leaf(entry.name)

    app, skipped = assemble_app([leaf(e) for e in index], get_specs=_registry, load_errors=load_commands_tolerant)
    return app if spec.name not in skipped else _full_app()


# --------------------------------------------------------------- built-ins
def _p(name: str, annotation: Any, *, default: Any = None, kind: Any = inspect.Parameter.KEYWORD_ONLY) -> inspect.Parameter:
    return inspect.Parameter(name, kind, default=default, annotation=annotation)


def _with_engine(g: Globals, fn: Callable[[Any], int]) -> int:
    if g.local:
        from fea.core.errors import InputError

        raise InputError("`fea job` needs the running engine: --local starts a fresh in-process engine that has no jobs",
                         hint="drop --local; start the engine with `fea serve`")
    engine = open_engine(g)
    try:
        return fn(engine)
    finally:
        _close_engine(engine)


def stop_engine(g: Globals) -> dict[str, Any]:
    """``fea stop``: ask the running engine to stop and wait until it has. No engine running is an answer, not an error."""
    from fea.core.errors import FeaError, InputError
    from fea.interfaces.client import ENV_URL, STOP_TIMEOUT_S, discovery_path

    if g.local:
        raise InputError("--local has no engine to stop: it runs a command in this process", hint="drop --local")
    try:
        engine = open_engine(g)
        try:
            jobs = [f"{j.id} ({j.command})" for j in engine.list_jobs(state="running")]
            limit = 0.0 if not g.wait else STOP_TIMEOUT_S if g.timeout is None else g.timeout
            stopped = engine.shutdown(limit)
        finally:
            _close_engine(engine)
    except FeaError as exc:
        if exc.code != "engine_not_running":
            raise
        named = g.url or os.environ.get(ENV_URL)
        looked = f"nothing answers at {named}" if named else f"none has announced itself in {discovery_path().parent}"
        return {"stopped": False, "running": False, "message": f"No engine is running: {looked}."}
    if not stopped and g.wait:
        err = FeaError(f"the engine at {engine.base_url} was asked to stop but has not ended within {limit:g} s", code="wait_timeout",
                       hint="give it longer: `fea stop --timeout 300`; or look at its window")
        err.exit_code = EXIT_TIMEOUT
        raise err
    message = f"Stopped the engine at {engine.base_url}." if stopped else f"Asked the engine at {engine.base_url} to stop; it is closing."
    if jobs:
        message += f" It was running {', '.join(jobs)}: a job that was cut off is marked interrupted, submit it again."
    return {"stopped": stopped, "running": not stopped, "url": engine.base_url, "jobs_running": jobs, "message": message}


def print_mcp_headers() -> int:
    """``fea mcp-headers``: one JSON object on standard output, ``{}`` whenever there is nothing to give, and no other output."""
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        from fea.interfaces import auth

        headers = auth.mcp_headers(os.environ.get(ENV_MCP_URL))
    except Exception:  # noqa: BLE001 - Claude Code reads this output; without the header the engine's own answer says what is wrong
        headers = {}
    finally:
        logging.disable(previous)
    _write_output(json.dumps(headers))
    return EXIT_OK


def serve_mcp_stdio(workspace: str | None, *, local: bool = False) -> int:
    """``fea mcp-stdio``: an engine of this process, served over MCP on standard input and output until the client closes them.

    Standard output carries protocol messages only, so everything else that is said, errors included, goes to standard error.
    """
    from fea.core.errors import FeaError

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    engine = None
    try:
        with contextlib.redirect_stdout(sys.stderr):  # loading the commands and the engine must not print there either
            from fea.core.config import apply_runtime_env
            from fea.interfaces.mcp import run_stdio
            from fea.interfaces.server import make_engine, require_command_modules

            apply_runtime_env()
            require_command_modules()
            engine = make_engine(workspace, local=local)
        return run_stdio(engine)
    except (FeaError, OSError, ValueError) as exc:
        hint = getattr(exc, "hint", None)
        _write(sys.stderr, f"the engine did not start: {getattr(exc, 'message', exc)}" + (f"\nhint: {hint}" if hint else ""))
        return getattr(exc, "exit_code", EXIT_ERROR)
    finally:
        if engine is not None:
            with contextlib.redirect_stdout(sys.stderr):
                _close_engine(engine)


def _add_builtins(app: App, get_specs: Callable[[], Mapping[str, Any]], load_errors: Callable[[], Mapping[str, str]]) -> None:
    from cyclopts import App, Parameter

    POS = inspect.Parameter.POSITIONAL_OR_KEYWORD

    def root(g: Globals, values: dict[str, Any]) -> int:
        app.help_print([], console=help_console())
        return EXIT_OK

    app.default(_cli_function("fea", [], root, show_globals=True))

    # version
    def version(g: Globals, values: dict[str, Any]) -> int:
        from fea import __version__

        emit(g, {"version": __version__}, text=f"fea {__version__}")
        return EXIT_OK

    app.command(_cli_function("version", [], version), name="version", help="Print the version of this build.")

    # commands
    def commands(g: Globals, values: dict[str, Any]) -> int:
        specs = get_specs()
        rows = [{"name": s.name, "cli": cli_path(s.name), "summary": s.summary, "long_running": s.long_running,
                 "read_only": s.read_only, "gpu": s.gpu} for s in sorted(specs.values(), key=lambda s: s.name)]
        errors = dict(load_errors())
        data: dict[str, Any] = {"commands": rows}
        if values.get("debug"):
            data["load_errors"] = errors
            data["modules"] = {s.name: getattr(s.handler, "__module__", "") for s in specs.values()}
        text = _rows_text([{k: r[k] for k in ("cli", "long_running", "summary")} for r in rows]) if rows else "(no commands registered)"
        if values.get("debug"):
            text += "\n\nload errors:\n" + ("\n".join(f"  {m}: {e}" for m, e in errors.items()) or "  (none)")
        emit(g, data, text=text)
        if errors and not values.get("debug"):
            note(g, f"note: {len(errors)} command module(s) failed to load; see `fea commands --debug`")
        return EXIT_ERROR if errors else EXIT_OK  # what loaded is listed, but a list that lacks commands is not a success

    app.command(_cli_function("commands", [_p("debug", Annotated[bool, Parameter(
        help="Also list command modules that failed to import, with the error, and each command's module.", negative=())], default=False)],
        commands), name="commands", help="List every registered command with its summary.")

    # schema
    def _fields_text(found: dict[str, Any]) -> str:
        rows = [{"name": f["name"], "takes": f["takes"], "default": "(needed)" if f["required"] else str(f["default"]).lower() if isinstance(f["default"], bool) else f["default"],
                 "meaning": f["meaning"]} for f in found["fields"]]
        if not any(row["takes"] for row in rows):  # the schema says it of none: the defaults show it
            rows = [{k: v for k, v in row.items() if k != "takes"} for row in rows]
        lines = [f"{found['field']} of {cli_path(found['name'])}", *(wrap(found["meaning"], text_width()) if found["meaning"] else []), "", _rows_text(rows)]
        if found["more"]:
            lines += ["", *wrap(f"These have fields of their own: {', '.join(found['more'])}. See `fea schema {found['name']} {found['more'][0]}`.", text_width())]
        return cli_words("\n".join(lines), _command_names())

    def schema(g: Globals, values: dict[str, Any]) -> int:
        from fea.engine.registry import get_command

        specs = get_specs()
        parts = [w.replace("-", "_") for p in values.get("command") or () for w in re.sub(r"\[\d*\]", "", p).split(".") if w]
        if parts:
            by_tool = {**{s.tool_name: s for s in specs.values()}, **{a: specs[n] for a, n in ALIASES.items() if n in specs}}
            n = next((n for n in range(len(parts), 0, -1) if "_".join(parts[:n]) in by_tool), 0)
            spec = by_tool["_".join(parts[:n])] if n else get_command(".".join(parts))  # which says that there is none
            if parts[n:]:
                found = explain_field(spec.name, schema_pair(spec)[0], parts[n:])
                emit(g, found, text=_fields_text(found))
                return EXIT_OK
            chosen = [spec]
        else:
            chosen = sorted(specs.values(), key=lambda s: s.name)
        docs = {}
        for spec in chosen:
            inp, out = schema_pair(spec)
            docs[spec.name] = {"name": spec.name, "cli": cli_path(spec.name), "summary": spec.summary,
                               "long_running": spec.long_running, "input": inp, "output": out,
                               "fingerprint": schema_fingerprint(inp, out)}
        data = next(iter(docs.values())) if parts else {"commands": docs}
        emit(g, data, text=json.dumps(data, indent=2, ensure_ascii=False))
        return EXIT_OK

    app.command(_cli_function("schema", [_p("command", Annotated[str, Parameter(help="Command name: geometry.import, or geometry import. "
                                             "A field of its input after it explains that field only: study.update solver.extra.")],
                                             default=inspect.Parameter.empty, kind=inspect.Parameter.VAR_POSITIONAL)], schema),
                name="schema", help="Print the input and output JSON schemas of a command (all commands when none is named); with a field after the command, "
                                    "the name, default and meaning of everything inside that field: `fea schema study.update solver.extra`.")

    # serve
    def serve(g: Globals, values: dict[str, Any]) -> int:
        from fea.core.errors import NotSupportedError

        if importlib.util.find_spec("fea.interfaces.server") is None:
            raise NotSupportedError("this build has no engine server (fea.interfaces.server is missing)",
                                    hint="run commands in this process with --local")
        server = importlib.import_module("fea.interfaces.server")
        target = getattr(server, "serve", None)
        if not callable(target):
            raise NotSupportedError("fea.interfaces.server has no serve() to start", hint="use --local")
        renamed = {"allow_origin": "allowed_origins", "allow_host": "allowed_hosts"}
        kwargs = {renamed.get(k, k): v for k, v in values.items() if v is not None and k != "no_mcp"}
        kwargs["local"] = g.local  # --local here: serve with the in-process LocalEngine
        if values.get("no_mcp"):
            kwargs["mcp"] = None
        accepted = inspect.signature(target).parameters
        note(g, "starting the engine in the foreground; Ctrl+C (or Ctrl+Break) stops it")
        result = target(**{k: v for k, v in kwargs.items() if k in accepted})
        return result if isinstance(result, int) else EXIT_OK

    app.command(_cli_function("serve", [
        _p("host", Annotated[str | None, Parameter(help="Loopback address to listen on (default 127.0.0.1).")]),
        _p("port", Annotated[int | None, Parameter(help="Port (default FEA_ENGINE_PORT or the server's fixed default; 0 picks a free one, which the discovery file reports).")]),
        _p("workspace", Annotated[str | None, Parameter(help="Workspace folder (default: the machine settings' workspace).")]),
        _p("state_dir", Annotated[str | None, Parameter(help="Folder for the token and discovery files (default FEA_STATE_DIR, or .fea in your user profile folder).")]),
        _p("no_mcp", Annotated[bool, Parameter(help="Do not mount the MCP server at /mcp.", negative=())], default=False),
        _p("allow_origin", Annotated[list[str] | None, Parameter(negative=(), help=(
            "A browser or webview origin that may call the engine, exactly as the browser sends it, e.g. http://tauri.localhost (repeatable; "
            "no wildcards). It still needs the token. Default: none."))]),
        _p("allow_non_loopback", Annotated[bool, Parameter(help="Allow --host to be an address beyond this machine (not recommended: the token is then the only protection).",
                                                           negative=())], default=False),
        _p("allow_host", Annotated[list[str] | None, Parameter(help="An extra Host header value to accept, for --allow-non-loopback (repeatable).", negative=())]),
        _p("log_level", Annotated[Literal["debug", "info", "warning", "error"] | None, Parameter(help="Server log level (default info).")]),
    ], serve), name="serve",
        help="Start the engine in the foreground: the HTTP API and MCP on a loopback port, announced in the discovery file. "
             "With --local it uses the in-process LocalEngine even when the engine service exists.")

    # stop
    def stop(g: Globals, values: dict[str, Any]) -> int:
        data = stop_engine(g)
        emit(g, data, text=data["message"])
        return EXIT_OK

    app.command(_cli_function("stop", [], stop), name="stop",
                help="Stop the running engine and wait until it has stopped (at most --timeout seconds; --no-wait returns at once). "
                     "A job that is running is cut off and marked interrupted; queued jobs wait for the next start.")

    # mcp-headers
    app.command(_cli_function("mcp-headers", [], lambda g, values: print_mcp_headers()), name="mcp-headers",
                help="For Claude Code's headersHelper: print the request headers for the engine's MCP server as one JSON object. "
                     f"They hold the engine's token only when {ENV_MCP_URL} is the running engine's own MCP address; otherwise this prints {{}}.")

    # mcp-stdio
    app.command(_cli_function("mcp-stdio", [_p("workspace", Annotated[str | None, Parameter(help="Workspace folder (default: the machine settings' workspace).")])],
                              lambda g, values: serve_mcp_stdio(values.get("workspace"), local=g.local)), name="mcp-stdio",
                help="Serve MCP on standard input and output, for a client that starts the engine as its child process. This is an engine of its own, not a bridge to "
                     "the one `fea serve` runs: a workspace belongs to one engine at a time, so it is refused while another engine has the same one. "
                     "With the global option --local nothing checks that.")

    # job group
    job_app = App(name="job", help="Inspect, follow and cancel the engine's jobs.")
    app.command(job_app)
    job_id = _p("job_id", Annotated[str, Parameter(help="The job id, e.g. job_3f9a1c2b7d.")], default=inspect.Parameter.empty, kind=POS)

    def job_get(g: Globals, values: dict[str, Any]) -> int:
        def go(engine: Any) -> int:
            job = engine.get_job(values["job_id"], with_events=bool(values.get("events")))
            emit(g, _record(job))
            return EXIT_OK
        return _with_engine(g, go)

    job_app.command(_cli_function("job get", [job_id, _p("events", Annotated[bool, Parameter(help="Include the job's events.", negative=())], default=False)], job_get),
                    name="get", help="Print a job record (state, progress, result or error).")

    def job_list(g: Globals, values: dict[str, Any]) -> int:
        limit = values.get("limit", 50)
        if limit < 1:
            raise CliUsageError(f"--limit must be at least 1, not {limit}")

        def go(engine: Any) -> int:
            jobs = engine.list_jobs(state=values.get("state"), limit=limit)
            rows = [_record(j) for j in jobs]
            emit(g, rows, text=_rows_text([{k: r.get(k) for k in ("id", "command", "state", "progress", "message", "created")} for r in rows]) if rows else "(no jobs)")
            return EXIT_OK
        return _with_engine(g, go)

    states = Literal["queued", "running", "succeeded", "failed", "cancelled", "interrupted"]
    job_app.command(_cli_function("job list", [_p("state", Annotated[states | None, Parameter(help="Only jobs in this state.")]),
                                               _p("limit", Annotated[int, Parameter(help="At most this many, newest first.")], default=50)], job_list),
                    name="list", help="List recent jobs, newest first.")

    def job_cancel(g: Globals, values: dict[str, Any]) -> int:
        def go(engine: Any) -> int:
            emit(g, _record(engine.cancel(values["job_id"])))
            return EXIT_OK
        return _with_engine(g, go)

    job_app.command(_cli_function("job cancel", [job_id], job_cancel), name="cancel",
                    help="Ask the engine to cancel a job; prints the job record.")

    def job_wait(g: Globals, values: dict[str, Any]) -> int:
        def go(engine: Any) -> int:
            job = follow_job(engine, values["job_id"], g)
            emit(g, _record(job))
            error = job_outcome_error(job)
            if error is not None:
                payload, code = _error_parts(error)
                _write(sys.stderr, f"error [{payload['code']}]: {payload['message']}")
                return code
            return EXIT_OK
        return _with_engine(g, go)

    job_app.command(_cli_function("job wait", [job_id], job_wait), name="wait",
                    help="Wait for a job to finish, showing progress on standard error; prints the final job record. "
                         "The exit code is the job's: 0 when it succeeded, else its error's code.")

    def job_events(g: Globals, values: dict[str, Any]) -> int:
        def go(engine: Any) -> int:
            jid, after = values["job_id"], values.get("after") or 0
            if values.get("follow"):
                seq = after
                while True:
                    for ev in engine.events(jid, after=seq):
                        seq = max(seq, ev.seq)
                        emit(g, ev.model_dump(mode="json"), text=f"{ev.seq:4d} {ev.time} {ev.kind:8s} "
                             f"{'' if ev.fraction is None else f'{100 * ev.fraction:3.0f}% '}{ev.message}")
                    if engine.get_job(jid).done and not engine.events(jid, after=seq):
                        return EXIT_OK
                    time.sleep(PROGRESS_POLL_S)
            events = [e.model_dump(mode="json") for e in engine.events(jid, after=after)]
            emit(g, events, text=_rows_text(events) if events else "(no events)")
            return EXIT_OK
        return _with_engine(g, go)

    job_app.command(_cli_function("job events", [job_id,
                                                 _p("after", Annotated[int, Parameter(help="Only events with a sequence number above this.")], default=0),
                                                 _p("follow", Annotated[bool, Parameter(help="Keep printing new events until the job finishes (one JSON document per line).", negative=())], default=False)],
                                  job_events),
                    name="events", help="Print a job's events (state changes and progress).")


# -------------------------------------------------------------- entry point
def _trailing_output(app: App, tokens: Sequence[str]) -> str | None:
    """The --output after the command name, for an error found before the options were read (a field named so does not count)."""
    try:
        _, apps, _ = app.parse_commands(tokens)
        if "fea_g_output" not in inspect.signature(apps[-1].default_command or apps[0].default_command).parameters:
            return None
    except Exception:  # noqa: BLE001 - only the format of an error message depends on this
        return None
    found = None
    for i, token in enumerate(tokens):
        flag, eq, inline = token.partition("=")
        value = inline if eq else tokens[i + 1] if i + 1 < len(tokens) else ""
        if flag == "--output" and value in ("json", "text"):
            found = value
    return found


def _split_json(app: App, tokens: Sequence[str]) -> Any | None:
    """The error for a line that cannot be parsed because a shell took a JSON text apart; None when that is not why."""
    try:
        _, apps, _ = app.parse_commands(tokens)
        examples = apps[-1].default_command.plan.json_examples
    except Exception:  # noqa: BLE001 - only the wording of an error message depends on this
        return None
    for i, token in enumerate(tokens):
        flag, eq, inline = token.partition("=")
        value = inline if eq else tokens[i + 1] if i + 1 < len(tokens) else ""
        if flag in examples and cli_json.stripped(value):
            return _lost_quotes(flag, value, examples[flag])
    return None


def _loose_values(app: App, tokens: Sequence[str], exc: Any) -> CliUsageError | None:
    """The error for values without an option in front of them (``fea study create "Bracket"``), with the options that take them."""
    loose = list(getattr(exc, "unused_tokens", None) or ())
    if not loose:
        return None
    path, apps, _ = app.parse_commands(tokens)
    plan = getattr(apps[-1].default_command, "plan", None)
    named, line = " and ".join(repr(v) for v in loose), " ".join(["fea", *path])  # no group yet: `fea`, not `fea `
    if plan is None or not plan.opts:
        return CliUsageError(f"`{line}` does not take {named}", f"see `{line} --help`")
    given = {t.partition("=")[0] for t in tokens}
    free = [o for o in plan.opts.values() if not o.positional and o.flag not in given]
    written = []
    for value in loose:
        if value[:1] in ("{", "[", "@"):  # JSON, or a file with it: which option was meant is not in the value
            written.append(f"JSON goes to one of {', '.join(o.flag for o in [*free, _Opt('', '', plan.json_flag, 'json')] if o.kind == 'json')}")
            break
        kinds = ("quantity", "number", "int") if value.lstrip("-+.")[:1].isdigit() else ("string",)
        taker = next((o for o in free if o.kind == "enum" and value in o.choices), None) or next((o for o in free if o.kind in kinds), None)
        if taker is not None:
            free.remove(taker)
            written.append(f'write {taker.flag} "{value}"' if " " in value else f"write {taker.flag} {value}")
    return CliUsageError(f"{named}: a value needs its option in front of it", "; ".join([*written, f"`{line} --help` lists the options"]))


def run(app: App, tokens: Sequence[str], leading: Mapping[str, Any] | None = None) -> int:
    """Run ``app`` on ``tokens`` with the given leading global options; returns the exit code."""
    from cyclopts.exceptions import CycloptsError

    marker = _LEADING.set(dict(leading or {}))
    tokens = list(tokens)
    line = _TOKENS.set(tuple(tokens))
    try:
        wants_help = not tokens or any(t in HELP_FLAGS for t in tokens)
        result = app(tokens, console=help_console() if wants_help else None)
    except CycloptsError as exc:
        return report_error(resolve_globals({"output": _trailing_output(app, tokens)}), _split_json(app, tokens) or _loose_values(app, tokens, exc) or exc)
    except KeyboardInterrupt:
        return EXIT_INTERRUPTED
    finally:
        _TOKENS.reset(line)
        _LEADING.reset(marker)
    return result if isinstance(result, int) else EXIT_OK


def help_only(tokens: Sequence[str], index: Sequence[IndexEntry]) -> bool:
    """True when ``tokens`` only ask for help on the root, a group or a built-in, or for the version."""
    if not tokens:
        return True
    if tokens[0] in ("version", "--version"):
        return True
    if tokens[-1] not in HELP_FLAGS:
        return False
    path = list(tokens[:-1])
    if not path:
        return True
    if path[0] in BUILTINS:
        return len(path) == 1 or (len(path) == 2 and path[1] in BUILTINS[path[0]])
    names = [[cli_segment(s) for s in e.name.split(".")] for e in index]
    leaves = {tuple(n) for n in names}
    groups = {tuple(n[:k]) for n in names for k in range(1, len(n))}
    return tuple(path) in groups and tuple(path) not in leaves
