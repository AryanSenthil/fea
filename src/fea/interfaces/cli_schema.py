"""Reading a command's JSON schema for the command line: how a field is written, and ``fea schema <command> <field>``.

``explain_field`` lists what goes inside one field of a command's input, with name, default and meaning, from the same
schema that MCP and HTTP publish: ``fea schema study.update solver.extra``.
"""

import importlib
import itertools
import json
from collections.abc import Mapping, Sequence
from typing import Any

#: Arguments whose schema only says "an object", and the model of what goes in: (command, argument) -> "module:name".
OPEN_OBJECTS = {("study.create", "study"): "fea.core.study:StudySpec", ("materials.check", "material"): "fea.core.materials:Material",
                ("results.face", "faces"): "fea.core.geometry:FaceSelector"}
#: How a kind of value (``schema_kind``) is named in the list of fields.
_TAKES = {"bool": "true | false", "int": "whole number", "number": "number", "string": "text", "quantity": "number or text with units"}
#: A longer choice of words than this (characters) is listed in the meaning of a field, not beside its name.
_LONG_CHOICE = 60
#: A schema that refers to itself is followed this far.
_MAX_DEPTH = 8


def deref(prop: Mapping[str, Any], defs: Mapping[str, Any]) -> dict[str, Any]:
    """A schema with its reference followed; what stands beside the reference (a description, a default) wins."""
    prop = dict(prop)
    seen = 0
    while "$ref" in prop and seen < 20:
        target = defs.get(str(prop.pop("$ref")).rsplit("/", 1)[-1], {})
        prop = {**target, **prop}
        seen += 1
    if "allOf" in prop and len(prop["allOf"]) == 1:
        inner = deref(prop.pop("allOf")[0], defs)
        prop = {**inner, **prop}
    return prop


def schema_kind(prop: Mapping[str, Any], defs: Mapping[str, Any]) -> tuple[str, tuple[Any, ...]]:
    """How a JSON-schema property is written on the command line, and its choices for an enum."""
    prop = deref(prop, defs)
    options = prop.get("anyOf") or prop.get("oneOf")
    if options:
        members = [deref(o, defs) for o in options if o.get("type") != "null"]
        types = [m.get("type") for m in members]  # a type may itself be a list
        if len(members) == 2 and "number" in types and "string" in types and all("enum" not in m and "format" not in m for m in members):
            return "quantity", ()
        if len(members) == 1:
            return schema_kind(members[0], defs)
        named = [m.get("enum", [m["const"]] if "const" in m else []) for m in members]  # "auto" or one of a list of names
        if all(named) and all(isinstance(v, str) for values in named for v in values):
            return "enum", tuple(dict.fromkeys(itertools.chain.from_iterable(named)))
        return "json", ()
    choices = [v for v in prop.get("enum", ([prop["const"]] if "const" in prop else [])) if v is not None]
    if choices:
        if all(isinstance(v, str) for v in choices) or all(isinstance(v, int) and not isinstance(v, bool) for v in choices):
            return "enum", tuple(choices)
        return "json", ()
    kind = prop.get("type")
    if isinstance(kind, list):
        kinds = {k for k in kind if k != "null"}
        kind = kinds.pop() if len(kinds) == 1 else None
    return {"boolean": "bool", "integer": "int", "number": "number", "string": "string"}.get(kind or "", "json"), ()


# --------------------------------------------------------------------------- what goes inside a field


def _objects(node: Any, defs: Mapping[str, Any], depth: int = 0) -> list[dict[str, Any]]:
    """The objects with named fields that a value of this schema is made of: itself, a choice of them, the items of a list."""
    if not isinstance(node, Mapping) or depth > _MAX_DEPTH:
        return []
    node = deref(node, defs)
    if node.get("properties"):
        return [node]
    parts = [*(node.get("anyOf") or []), *(node.get("oneOf") or []), *(node.get("prefixItems") or []), node.get("items"), node.get("additionalProperties")]
    found = [o for part in parts for o in _objects(part, defs, depth + 1)]
    return list({json.dumps(o, sort_keys=True): o for o in found}.values())


def has_fields(command: str, key: str, node: Any, defs: Mapping[str, Any]) -> bool:
    """True when there is more to read inside this argument of ``command``."""
    return (command, key) in OPEN_OBJECTS or bool(_objects(node, defs))


def _kind(node: Mapping[str, Any]) -> str | None:
    """The name of one kind of entry: "force" for an object whose first field is always ``"force"``."""
    first = next(iter(node["properties"].values()))
    return str(first["const"]) if "const" in first else None


def _open_schema(command: str, argument: str) -> dict[str, Any]:
    from pydantic import TypeAdapter  # reads a model and a choice of models (FaceSelector) alike

    module, _, name = OPEN_OBJECTS[command, argument].partition(":")
    return TypeAdapter(getattr(importlib.import_module(module), name)).json_schema()


def _find(schema: Mapping[str, Any], path: Sequence[str]) -> tuple[dict[str, Any], Mapping[str, Any]] | list[str]:
    """The schema at a path and the definitions it refers to, or the names that exist where the path leaves the schema."""
    from fea.core.errors import InputError

    defs = schema.get("$defs", {})
    here = deref(schema, defs)
    for i, part in enumerate(path):
        objects = _objects(here, defs)
        kinds = {_kind(o): o for o in objects}
        found = {json.dumps(o["properties"][part], sort_keys=True): o for o in objects if part in o["properties"]}
        if part in kinds and len(objects) > 1:
            here = kinds[part]
        elif len(found) > 1:
            names = [_kind(o) or "?" for o in found.values()]
            raise InputError(f"'{part}' is not the same in {' and '.join(names)}",
                             hint=f"name the kind before it: {'.'.join([*path[:i], names[0], *path[i:]])}")
        elif found:
            here = deref(next(iter(found.values()))["properties"][part], defs)
        else:
            return [str(k) for k in kinds] if len(objects) > 1 and None not in kinds else [name for o in objects for name in o["properties"]]
    return here, defs


def _takes(prop: Mapping[str, Any], defs: Mapping[str, Any]) -> str | None:
    """What a value looks like, in words; None when the schema does not say."""
    kind, choices = schema_kind(prop, defs)
    if kind == "enum":
        return " | ".join(map(str, choices))
    if kind != "json":
        return _TAKES[kind]
    members = [m for m in (deref(o, defs) for o in prop.get("anyOf") or prop.get("oneOf") or [prop]) if m.get("type") != "null"]
    if len(members) != 1:
        return "object" if _objects(prop, defs) else None
    if members[0].get("prefixItems"):
        return f"list of {len(members[0]['prefixItems'])}"
    return {"array": "list", "object": "object"}.get(str(members[0].get("type")))


def _meaning(prop: Mapping[str, Any], defs: Mapping[str, Any]) -> str:
    """The description of a field, else that of its one type or of the values in its list, else the kinds it can be."""
    prop = deref(prop, defs)
    if prop.get("description"):
        return " ".join(str(prop["description"]).split())
    members = [m for m in prop.get("anyOf") or prop.get("oneOf") or [] if m.get("type") != "null"]
    if len(members) == 1:
        return _meaning(members[0], defs)
    if prop.get("prefixItems") and not _objects(prop, defs):
        return _meaning(prop["prefixItems"][0], defs)
    kinds = [k for k in map(_kind, _objects(prop, defs)) if k]
    return f"One of: {', '.join(kinds)}." if len(kinds) > 1 else ""


def _row(name: str, prop: Mapping[str, Any], defs: Mapping[str, Any], required: bool) -> dict[str, Any]:
    prop = deref(prop, defs)
    takes, meaning = _takes(prop, defs), _meaning(prop, defs)
    if takes and len(takes) > _LONG_CHOICE:
        takes, meaning = "text", f"{meaning} One of: {takes.replace(' | ', ', ')}.".strip()
    return {"name": name, "takes": takes, "default": prop.get("default"), "required": required, "meaning": meaning}


def explain_field(command: str, input_schema: Mapping[str, Any], path: Sequence[str]) -> dict[str, Any]:
    """What goes inside the field at ``path`` of a command's input: a row (name, what it takes, default, meaning) for each field.

    A choice of entries (the kinds of load) gives a row for each kind, and a plain value one row for itself. ``more`` names the
    paths that hold fields of their own. The object an argument leaves open (``OPEN_OBJECTS``) is read as part of the command:
    ``solver.extra`` of study.create is that of its ``study``.
    """
    from fea.core.errors import InputError

    found = _find(input_schema, path[:1])
    argument = next((a for c, a in OPEN_OBJECTS if c == command), None)
    if argument is not None and (path[0] == argument or isinstance(found, list)):
        inner = path[1:] if path[0] == argument else path
        inside = _find(_open_schema(command, argument), inner)
        found = inside if isinstance(inside, tuple) or path[0] == argument else [*found, *inside]
    elif isinstance(found, tuple):
        found = _find(input_schema, path)
    if isinstance(found, list):
        import difflib

        near = difflib.get_close_matches(path[-1], found, n=1)
        raise InputError(f"{command} has no field '{'.'.join(path)}'" + (f"; did you mean '{near[0]}'?" if near else ""),
                         hint=f"the fields there are: {', '.join(dict.fromkeys(found))}" if found else f"'{'.'.join(path[:-1])}' has no fields of its own")
    node, defs = found
    objects = _objects(node, defs)
    rows, more = [], []
    if len(objects) == 1:
        required = objects[0].get("required", ())
        for name, prop in objects[0]["properties"].items():
            rows.append(_row(name, prop, defs, name in required))
            more += [name] if _objects(prop, defs) else []
    elif objects:
        rows = [{"name": _kind(o) or str(o.get("title", "")), "takes": "object", "default": None, "required": False, "meaning": _meaning(o, defs)} for o in objects]
        more = [r["name"] for r in rows]
    else:
        rows = [_row(path[-1], node, defs, False)]
    dotted = ".".join(path)
    return {"name": command, "field": dotted, "meaning": _meaning(node, defs) if objects else "", "fields": rows, "more": [f"{dotted}.{name}" for name in more]}
