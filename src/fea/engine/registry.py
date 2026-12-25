"""The one command layer. Every capability is registered here once; MCP, HTTP and the CLI are
generated from this registry, so the three interfaces cannot drift apart.

A command is a plain function ``handler(ctx, args) -> output`` where ``args`` and ``output`` are
pydantic models. Long-running commands run as jobs in a worker process; they report progress through
``ctx.progress`` and stop when ``ctx.check_cancelled`` raises.
"""

from __future__ import annotations

import copy
import itertools
import json
import logging
import math
import os
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ValidationError

from fea.core.errors import FeaError, InputError, UnitError
from fea.core.workspace import Workspace
from fea.engine.problems import (
    explain,
    field_description,
    field_names,
    find,
    first_sentence,
    force_note,
    kind_example,
    quantity_at,
)

log = logging.getLogger(__name__)

#: At most this many problems are spelled out in the message of an input error; all of them are in ``details``.
MAX_PROBLEMS_IN_MESSAGE = 5
#: Random bytes in an incident id (written as hex); the interfaces use the same length.
INCIDENT_ID_BYTES = 4
#: The hint of an error that is the engine's fault.
INTERNAL_ERROR_HINT = "this is a fault in the engine, not a mistake in the request; report the incident id"
#: A plain value that was refused is echoed in ``details`` up to this many characters.
MAX_INPUT_ECHO_CHARS = 200


@runtime_checkable
class Context(Protocol):
    """What a command handler may use. The engine supplies the real one; tests can use ``LocalContext``."""

    workspace: Workspace
    job_id: str | None

    def progress(self, fraction: float | None, message: str = "") -> None:
        """Report progress (0..1, or None when unknown) with a short plain-language message."""

    def check_cancelled(self) -> None:
        """Raise ``JobCancelled`` if the job was cancelled. Call between stages and inside long loops."""


@dataclass
class LocalContext:
    """A context for direct calls and tests: no job, progress kept in a list."""

    workspace: Workspace
    job_id: str | None = None
    events: list[tuple[float | None, str]] = field(default_factory=list)
    #: The job lanes of the engine that runs this call (``fea.engine.scheduler.LaneSpec``); None without an engine
    #: service, where a job runs in this process.
    lanes: tuple[Any, ...] | None = None

    def progress(self, fraction: float | None, message: str = "") -> None:
        self.events.append((fraction, message))

    def check_cancelled(self) -> None:
        return None


class ImageOutput(BaseModel):
    """Return this (or include it as a field) for a rendered view; MCP sends it as an image."""

    path: str
    mime_type: str = "image/png"
    width: int | None = None
    height: int | None = None
    caption: str = ""


@dataclass(frozen=True)
class CommandSpec:
    name: str  # dotted, e.g. "geometry.import"; MCP tool "geometry_import"; CLI "fea geometry import"
    summary: str  # one line, shown in tool lists and --help
    input_model: type[BaseModel]
    output_model: type[BaseModel] | None
    handler: Callable[[Context, Any], Any]
    description: str = ""  # longer help: when to use it, what it returns
    long_running: bool = False  # run as a job (MCP task, HTTP 202, CLI --wait)
    read_only: bool = True  # False when it changes the workspace
    gpu: bool = False  # needs a GPU lane
    tags: tuple[str, ...] = ()
    #: Optional per-job answer to "does this job need a GPU lane?", given the validated arguments. It
    #: overrides ``gpu`` for routing only; a command's interface never changes with its arguments.
    gpu_for: Callable[[Any], bool] | None = None
    #: The job wants a GPU lane and also has something to do without one: it takes a CPU lane in an engine that has no GPU lane.
    gpu_optional: bool = False
    #: The job takes the whole machine: every lane, all cores, no memory cap. Other jobs wait for it.
    exclusive: bool = False
    #: Optional per-job answer to "does this job need the whole machine?", given the validated arguments.
    exclusive_for: Callable[[Any], bool] | None = None
    #: What clients are told about a command that changes the workspace: True when it can remove or overwrite
    #: something, False when it only adds. None means "not read_only" (the cautious answer).
    destructive: bool | None = None
    #: Running it again with the same arguments changes nothing further.
    idempotent: bool = False

    def needs_gpu(self, args: Any) -> bool:
        return self.gpu if self.gpu_for is None else bool(self.gpu_for(args))

    def needs_exclusive(self, args: Any) -> bool:
        return self.exclusive if self.exclusive_for is None else bool(self.exclusive_for(args))

    @property
    def is_destructive(self) -> bool:
        """Whether clients should treat the command as able to remove or overwrite something."""
        return not self.read_only if self.destructive is None else self.destructive

    @property
    def tool_name(self) -> str:
        return self.name.replace(".", "_")


REGISTRY: dict[str, CommandSpec] = {}


def command(
    name: str,
    *,
    summary: str,
    input: type[BaseModel],
    output: type[BaseModel] | None = None,
    description: str = "",
    long_running: bool = False,
    read_only: bool = True,
    gpu: bool = False,
    tags: tuple[str, ...] = (),
    gpu_for: Callable[[Any], bool] | None = None,
    gpu_optional: bool = False,
    exclusive: bool = False,
    exclusive_for: Callable[[Any], bool] | None = None,
    destructive: bool | None = None,
    idempotent: bool = False,
):
    """Register a command handler. Use as a decorator on ``def handler(ctx, args)``."""

    def decorate(fn: Callable[[Context, Any], Any]):
        if name in REGISTRY and REGISTRY[name].handler is not fn:
            raise RuntimeError(f"command '{name}' is registered twice")
        if read_only and destructive:
            raise RuntimeError(f"command '{name}' is read-only, so it cannot be destructive")
        tool = name.replace(".", "_")
        clash = next((other for other, spec in REGISTRY.items() if other != name and spec.tool_name == tool), None)
        if clash is not None:  # interfaces address a command by its tool name too: it must name one command
            raise RuntimeError(f"commands '{name}' and '{clash}' would both be the tool '{tool}'")
        REGISTRY[name] = CommandSpec(
            name=name, summary=summary, input_model=input, output_model=output, handler=fn,
            description=description or (fn.__doc__ or "").strip(), long_running=long_running,
            read_only=read_only, gpu=gpu, tags=tags, gpu_for=gpu_for, gpu_optional=gpu_optional, exclusive=exclusive,
            exclusive_for=exclusive_for, destructive=destructive, idempotent=idempotent,
        )
        return fn

    return decorate


def get_command(name: str) -> CommandSpec:
    """A command by its dotted name or by its tool name (every period written as an underscore)."""
    spec = REGISTRY.get(name)
    if spec is None:
        spec = next((s for s in REGISTRY.values() if s.tool_name == name), None)
    if spec is None:
        raise InputError(f"unknown command '{name}'", hint=f"commands: {', '.join(sorted(REGISTRY))}")
    return spec


# ----------------------------------------------------------------------------- schemas
#: Schema keywords whose value is data, not a schema: never rewritten.
_DATA_KEYWORDS = frozenset({"default", "examples", "const", "enum"})


def _generated_title(name: str) -> str:
    """The title pydantic writes for a field of that name when the model gives none."""
    return name.title().replace("_", " ").strip()


def _drop_titles(node: Any, generated: str | None = None) -> Any:
    if isinstance(node, list):
        return [_drop_titles(item) for item in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "title" and isinstance(value, str) and value == generated:
            continue
        if key == "properties" and isinstance(value, dict):
            out[key] = {name: _drop_titles(child, _generated_title(name)) for name, child in value.items()}
        elif key in ("$defs", "definitions") and isinstance(value, dict):
            out[key] = {name: _drop_titles(child, name) for name, child in value.items()}
        else:
            out[key] = value if key in _DATA_KEYWORDS else _drop_titles(value)
    return out


def drop_generated_titles(schema: Mapping[str, Any], model_name: str | None = None) -> dict[str, Any]:
    """A copy of a JSON schema without the titles pydantic generates.

    Dropped: a field's title when it is only the field name in other words (``wall_thickness`` gives
    "Wall Thickness"), and a model's title when it is only its class name. A title somebody wrote stays.
    """
    return _drop_titles(dict(schema), model_name)


#: The text ``fea.core.units`` gives a quantity: nothing but its unit and an example.
_QUANTITY_TEXT = re.compile(r"A number in (\S+), or text with units such as '[^']*'\.")
_SCHEMA_REF = "#/$defs/"


def _shared_part(node: Mapping[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """The part of a schema node that other nodes repeat word for word, with a name for it: a quantity (its unit and example)
    or a choice between models (the rules that pick faces). None for any other node."""
    quantity = _QUANTITY_TEXT.fullmatch(str(node.get("description", "")))
    if quantity and "anyOf" in node:
        unit = re.sub(r"\W+", "_", quantity[1].replace("^", "").replace("/", "_per_")).strip("_")
        return f"quantity_{unit}", {k: node[k] for k in ("anyOf", "description")}
    if "discriminator" in node and "oneOf" in node:
        members = [str(m.get("$ref", "")).removeprefix(_SCHEMA_REF) for m in node["oneOf"]]
        return os.path.commonprefix(members) or "AnyOf" + "Or".join(members), {k: node[k] for k in ("discriminator", "oneOf")}
    return None


def _schema_dicts(node: Any) -> Iterator[dict[str, Any]]:
    """Every schema in a schema (and its named parts); data such as defaults and examples is left out."""
    if isinstance(node, list):
        for item in node:
            yield from _schema_dicts(item)
    elif isinstance(node, dict):
        yield node
        for key, value in node.items():
            if key not in _DATA_KEYWORDS:
                yield from _schema_dicts(value)


def share_repeats(schema: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of a JSON schema in which a quantity or a choice of rules that comes back is written once, in ``$defs``.

    The meaning is the same: every use refers to it and keeps its own description and default. In study.update "a number
    in m, or text with units" and the seven rules that pick faces come back about a hundred times.
    """
    out = copy.deepcopy(dict(schema))
    found: dict[str, tuple[str, dict[str, Any], list[dict[str, Any]]]] = {}
    for node in _schema_dicts(out):
        shared = _shared_part(node)
        if shared is not None:
            found.setdefault(json.dumps(shared[1], sort_keys=True), (*shared, []))[2].append(node)
    defs = out.get("$defs", {})
    for name, part, nodes in found.values():
        if len(nodes) < 2:
            continue
        free = next(n for n in itertools.chain([name], (f"{name}_{i}" for i in itertools.count(2))) if n not in defs)
        for node in nodes:
            for key in part:
                del node[key]
            node["$ref"] = _SCHEMA_REF + free
        defs[free] = part
    return {**out, "$defs": defs} if defs else out


def truly_required(model: type[BaseModel], listed: Iterable[str]) -> list[str]:
    """Of the names a schema lists under ``required``, those the model cannot be validated without."""
    needed: set[str] = set()
    for name, info in model.model_fields.items():
        if info.is_required():
            needed.update(str(n) for n in (name, info.alias, info.validation_alias) if isinstance(n, str))
    return [name for name in listed if name in needed]


def input_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The JSON schema of a command's input (validation mode), with ``required`` as the command uses it.

    A model may list a field it does not need under ``required`` so that the command line takes it by place
    (results.fields does for ``result_id``, and runs without one). MCP, HTTP and ``fea schema`` publish this
    schema, which names only what the command cannot do without; the command line reads the model's own list too.
    """
    schema = model.model_json_schema(mode="validation")
    if "required" in schema:
        schema["required"] = truly_required(model, schema["required"])
        if not schema["required"]:
            del schema["required"]
    return schema


def command_schemas(spec: CommandSpec, *, titles: bool = True) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The input schema (validation mode) and the output schema (serialization mode, or None) of a command.

    With ``titles=False`` they are as short as they get without losing a meaning, for a tool list that a model reads:
    without the titles pydantic generates (``drop_generated_titles``), and in the input what repeats is written once
    (``share_repeats``).
    """
    inp = input_schema(spec.input_model)
    out = spec.output_model.model_json_schema(mode="serialization") if spec.output_model is not None else None
    if titles:
        return inp, out
    return (
        share_repeats(drop_generated_titles(inp, spec.input_model.__name__)),
        drop_generated_titles(out, spec.output_model.__name__) if out is not None else None,
    )


# ----------------------------------------------------------------------------- arguments
def field_path(loc: Iterable[Any]) -> str:
    """A pydantic error location as text: ``("loads", 0, "force")`` is ``loads[0].force``."""
    out = ""
    for part in loc:
        out += f"[{part}]" if isinstance(part, int) else ("." if out else "") + str(part)
    return out


def input_error(exc: ValidationError, model: type[BaseModel] | None = None, *, command: str | None = None) -> InputError:
    """One ``InputError`` for a pydantic error on a command's arguments (``UnitError`` when a quantity could not be read).

    ``details["errors"]`` lists every problem: ``field`` (a path such as ``loads[0].force``), ``loc`` (the same path
    as a list), ``message`` (in the words of ``fea.engine.problems``), ``type`` (pydantic's error type, or
    ``unit_error``), ``description`` (what the input schema says about that field, when it says anything) and
    ``input`` (the refused value, when it is a plain one). The hint is about the first problem. ``model`` is what was
    validated: the input of ``command``, or a part of it that the command checks itself (a whole study).
    """
    return _input_error(exc.errors(include_url=False), model, command)


def _input_error(errors: Iterable[Mapping[str, Any]], model: type[BaseModel] | None, command: str | None) -> InputError:
    """``input_error`` for problems in pydantic's form: ``loc``, ``msg``, ``type``, ``input`` and ``ctx``."""
    problems: list[dict[str, Any]] = []
    said: list[str] = []  # pydantic's own words, which name the tag of a union
    for err in errors:
        loc = [part if isinstance(part, int) else str(part) for part in err.get("loc", ())]
        unit = isinstance((err.get("ctx") or {}).get("error"), UnitError)
        kind = str(err.get("type", ""))
        said.append(str(err.get("msg", "invalid value")).removeprefix("Value error, "))
        if bound_on_non_finite(err):
            kind, said[-1] = "finite_number", NOT_FINITE
        problem: dict[str, Any] = {
            "field": field_path(loc), "loc": loc,
            "message": explain(model, loc, kind, said[-1]),
            "type": "unit_error" if unit else kind,
        }
        described = field_description(model, loc)
        if described:
            problem["description"] = described
        value = err.get("input")
        if err.get("type") != "missing" and (value is None or isinstance(value, (bool, int, float, str))):
            if isinstance(value, float) and not math.isfinite(value):
                value = str(value)  # JSON has no word for these
            problem["input"] = value[:MAX_INPUT_ECHO_CHARS] if isinstance(value, str) else value
        problems.append(problem)
    shown = [f"{p['field']}: {p['message']}" if p["field"] else p["message"] for p in problems[:MAX_PROBLEMS_IN_MESSAGE]]
    message = "; ".join(shown) or "the arguments are not valid"
    if len(problems) > MAX_PROBLEMS_IN_MESSAGE:
        message += f" (and {len(problems) - MAX_PROBLEMS_IN_MESSAGE} more)"
    is_unit = any(p["type"] == "unit_error" for p in problems)
    kind = UnitError if is_unit else InputError
    return kind(message, hint=_input_hint(problems, model, command, said[0] if said else ""), details={"errors": problems})


def _input_hint(problems: list[dict[str, Any]], model: type[BaseModel] | None, command: str | None, said: str = "") -> str:
    """What to do about the first problem (``said``: pydantic's words for it). Every refused input gets one."""
    first = problems[0] if problems else {}
    field_name, described = first.get("field", ""), first.get("description")
    if first.get("type") == "unit_error":
        quantity = quantity_at(model, first["loc"])
        if quantity:
            hint = f"'{field_name}' takes a number in {quantity[0]}, or text with units: write it like '{quantity[1]}'"
            return hint + force_note(quantity[0], first["message"])
        takes = "a number in SI units, or text with units such as '2 mm' or '200 GPa'"
        return f"'{field_name}' takes {takes}" if field_name else f"a quantity is {takes}"
    if described and field_name:
        return f"'{field_name}' takes: {first_sentence(described)}"
    loc = first.get("loc", [])
    entry = kind_example(model, loc, said)
    if entry:  # a kind that is missing or unknown: the message names the kinds, this shows one
        return entry
    for n in range(len(loc) - 1, 0, -1):  # further in: the message says what is wrong there, so name the neighbours of that field
        place = find(model, loc[:n])
        if place is not None and field_names(place.type):
            return f"the fields of '{place.path}' are [{', '.join(field_names(place.type))}]"
    fields = ", ".join(field_names(model)) or "none"
    own = REGISTRY.get(command or "")
    if model is not None and own is not None and own.input_model is not model:  # a part of the input that the command checks itself
        return f"the fields of the {model.__name__.removesuffix('Spec').lower()} are [{fields}]"
    return f"the arguments of '{command}' are: {fields}" if command else f"the arguments are: {fields}"


#: What a number that is NaN or an infinity is told, whichever check found it.
NOT_FINITE = "Input should be a finite number"
#: pydantic's error types for a number outside a bound; NaN fails each of them, whatever the bound.
_BOUND_ERRORS = frozenset({"less_than", "less_than_equal", "greater_than", "greater_than_equal"})


def _is_non_finite(value: Any) -> bool:
    """True for NaN and the infinities, as a number or as the text a numeric field reads them from ('nan', '-inf')."""
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return False
    return isinstance(value, float) and not math.isfinite(value)


def bound_on_non_finite(err: Mapping[str, Any]) -> bool:
    """True for pydantic's complaint about a bound when the value is NaN or an infinity.

    'nan' fails every comparison, so pydantic reports the bound ("less than or equal to 3600"): that is not the fault,
    and a value inside the bound would not be the cure. ``NOT_FINITE`` is what to say instead.
    """
    return str(err.get("type", "")) in _BOUND_ERRORS and _is_non_finite(err.get("input"))


def _bools_read_as_numbers(given: Any, by_alias: Any, by_name: Any, loc: tuple[Any, ...] = ()) -> Iterator[tuple[tuple[Any, ...], bool]]:
    """Where the caller gave true or false and the command read a number (pydantic takes true for 1), with the value.

    ``by_alias`` and ``by_name`` are the validated input dumped both ways: a caller may use either name of a field.
    """
    if isinstance(given, bool):
        if isinstance(by_alias, (int, float)) and not isinstance(by_alias, bool):
            yield loc, given
    elif isinstance(given, Mapping) and isinstance(by_alias, Mapping) and isinstance(by_name, Mapping):
        read: dict[Any, tuple[Any, Any]] = {}
        for (alias, a), (name, b) in zip(by_alias.items(), by_name.items(), strict=False):
            read[alias] = read[name] = (a, b)
        for key, item in given.items():
            if key in read:
                yield from _bools_read_as_numbers(item, *read[key], (*loc, str(key)))
    elif isinstance(given, (list, tuple)) and isinstance(by_alias, (list, tuple)) and isinstance(by_name, (list, tuple)):
        if len(given) == len(by_alias) == len(by_name):
            for i, item in enumerate(given):
                yield from _bools_read_as_numbers(item, by_alias[i], by_name[i], (*loc, i))


def _non_finite(value: Any, loc: tuple[Any, ...] = ()) -> Iterator[tuple[tuple[Any, ...], float]]:
    """Where a value holds a number that is not finite (NaN or an infinity), with the number."""
    if isinstance(value, float):
        if not math.isfinite(value):
            yield loc, value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _non_finite(item, (*loc, str(key)))
    elif isinstance(value, (list, tuple, set, frozenset)):
        for i, item in enumerate(value):
            yield from _non_finite(item, (*loc, i))


def validate_args(spec: CommandSpec, args: BaseModel | Mapping[str, Any]) -> BaseModel:
    """The validated input of a command. Wrong arguments raise ``InputError`` (see ``input_error``), nothing else.

    Field names and aliases are both accepted, so arguments that were stored by alias validate again.
    A number that is not finite is refused wherever the caller gave one (NaN, an infinity, the text "nan" in a
    numeric field, a JSON number too large for a float): no command computes anything sound from it. A default
    the command itself declares is not looked at. So is true or false where a number is asked: pydantic would
    read true as 1 (``limit: true`` gave one row), and nobody who writes true means the number.
    """
    if isinstance(args, spec.input_model):
        model = args
    else:
        try:
            model = spec.input_model.model_validate(args, by_alias=True, by_name=True)
        except ValidationError as exc:
            raise input_error(exc, spec.input_model, command=spec.name) from None
        flags = list(_bools_read_as_numbers(args, model.model_dump(by_alias=True), model.model_dump(by_alias=False)))
        if flags:
            errors = [{"loc": loc, "msg": f"Input should be a number, not {'true' if value else 'false'}", "type": "bool_for_number",
                       "input": value} for loc, value in flags]
            raise _input_error(errors, spec.input_model, spec.name)
    bad = list(_non_finite(model.model_dump(by_alias=True, exclude_unset=True)))
    if bad:
        errors = [{"loc": loc, "msg": NOT_FINITE, "type": "finite_number", "input": value} for loc, value in bad]
        raise _input_error(errors, spec.input_model, spec.name)
    return model


# ----------------------------------------------------------------------------- outputs
def _json_fallback(value: Any) -> Any:
    """Values JSON has no word for: NumPy scalars and arrays become numbers and lists, anything else its text."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def to_json(value: Any) -> Any:
    """Any value as JSON-safe data: models by alias, tuples and sets as lists, paths as text, NumPy as numbers."""
    from pydantic_core import to_jsonable_python

    return to_jsonable_python(value, by_alias=True, fallback=_json_fallback)


def check_output(spec: CommandSpec, output: Any) -> Any:
    """A command's output as an instance of its output model (unchanged when the command declares none).

    An output that does not fit is the command's fault, not the caller's: ``internal_error``.
    """
    model = spec.output_model
    if model is None or isinstance(output, model):
        return output
    raw = output.model_dump(by_alias=True) if isinstance(output, BaseModel) else output
    try:
        return model.model_validate(raw, by_alias=True, by_name=True)
    except ValidationError as exc:
        said = f"command '{spec.name}' returned output that does not match its output model {model.__name__}"
        raise incident_error(said, exc, said=said, details={"command": spec.name, "output_model": model.__name__}) from None


def result_json(spec: CommandSpec, output: Any) -> dict[str, Any] | None:
    """What a job stores as its result: the output through the output model, by alias, as a JSON object.

    An output that is not an object (a list, a number) is stored as ``{"value": ...}``; no output as None.
    """
    output = check_output(spec, output)
    if output is None:
        return None
    data = to_json(output)
    return data if isinstance(data, dict) else {"value": data}


def incident_error(
    what: str, exc: BaseException | None = None, *, said: str = "internal error", details: Mapping[str, Any] | None = None
) -> FeaError:
    """Log a fault of the engine under a short incident id and return the error a caller is given.

    The caller sees ``<said> (incident <id>); the engine log has the details`` with the code ``internal_error``.
    What went wrong (``what``, and the traceback of ``exc``) goes to the log under the same id and nowhere else:
    the text of an unexpected exception can hold paths and data, and it tells the caller nothing they can act on.
    ``said`` must not hold such text either. Both interfaces answer their own faults the same way.
    """
    incident = os.urandom(INCIDENT_ID_BYTES).hex()
    log.error("internal error %s: %s", incident, what, exc_info=exc)
    return FeaError(
        f"{said} (incident {incident}); the engine log has the details", code="internal_error", hint=INTERNAL_ERROR_HINT,
        details={"incident": incident, **(details or {})},
    )


def error_json(exc: BaseException, *, what: str | None = None, details: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """An error as the JSON object stored on a failed job.

    One of the engine's own errors (``FeaError``: wrong input, a missing tool, ...) is stored as it is. Anything
    else is an unexpected failure: it is logged under an incident id (``incident_error``; ``what`` says what
    failed, ``details`` are added to the stored error) and the stored message names the incident, not the exception.
    """
    if not isinstance(exc, FeaError):
        exc = incident_error(what or f"unexpected {type(exc).__name__}", exc, details=details)
    return to_json(exc.to_dict())


def call(name: str, args: BaseModel | dict[str, Any], ctx: Context) -> Any:
    """Validate ``args``, run a command in this process, and return its output through its output model."""
    spec = get_command(name)
    return check_output(spec, spec.handler(ctx, validate_args(spec, args)))


def load_commands() -> dict[str, CommandSpec]:
    """Import every module that registers commands and return the registry."""
    import importlib
    import pkgutil

    import fea.commands as pkg

    for mod in pkgutil.iter_modules(pkg.__path__):
        importlib.import_module(f"{pkg.__name__}.{mod.name}")
    return REGISTRY
