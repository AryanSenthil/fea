"""What is wrong with a command's arguments, in plain words: for the registry's own errors, the command line, HTTP and MCP.

pydantic names the place of an error as a path that also holds a tag for the member of a union it tried:
``("loads", 0, "force", "vector", 2)``, where "force" is no field but the kind of that load. ``find`` follows such a
path through the types of the input model. So a hint can name the unit of the very field that was wrong (a moment in
N*m, not "2 mm"), and a message can say which kinds exist or what shape a value has.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from inspect import cleandoc
from types import UnionType
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel, TypeAdapter, ValidationError, WithJsonSchema
from pydantic.fields import FieldInfo

#: How ``fea.core.units`` describes a quantity in a schema: its SI unit and an example.
_QUANTITY = re.compile(r"A number in (?P<unit>.+?), or text with units such as '(?P<example>[^']*)'")
_DISCRIMINATOR = re.compile(r"discriminator '(\w+)'|found using '(\w+)'")
_REFUSED_TAG = re.compile(r"Input tag '(.*)' found using")
_REFUSED_TEXT = re.compile(r"^'(.*)' has the wrong kind of unit")
#: Units of mass that people write for a force, and the force unit they mean.
_MASS_FOR_FORCE = {"lb": "lbf", "lbs": "lbf", "pound": "lbf", "pounds": "lbf", "kg": "kgf", "kilogram": "kgf", "kilograms": "kgf"}
#: Where a sentence ends: not after "e.g." or "i.e.".
_SENTENCE_END = re.compile(r"(?<=[.!?])(?<!e\.g\.)(?<!i\.e\.) (?=[A-Z'{(])")
_SEQUENCES = (list, set, frozenset, Sequence)


@dataclass(frozen=True)
class Place:
    """A field inside a command's arguments: its path as the caller writes it, and its type."""

    path: str
    type: Any = None
    metadata: tuple[Any, ...] = ()
    field: FieldInfo | None = None  # the last field with a name on the path
    inside: bool = False  # the place is an item of that field's list, not the field itself


# --------------------------------------------------------------------------- following a path through the types


def _is_model(tp: Any) -> bool:
    return isinstance(tp, type) and issubclass(tp, BaseModel)


def _unwrap(tp: Any, metadata: tuple[Any, ...] = ()) -> tuple[Any, tuple[Any, ...]]:
    while get_origin(tp) is Annotated:
        metadata = (*metadata, *tp.__metadata__)
        tp = get_args(tp)[0]
    return tp, metadata


def _members(tp: Any) -> list[Any]:
    """The members of a union without None, or nothing for any other type."""
    return [m for m in get_args(tp) if m is not type(None)] if get_origin(tp) in (Union, UnionType) else []


def _tags(model: Any, field: str | None = None) -> list[str]:
    """The values of a model's one-value ``Literal`` fields (``kind: Literal["force"]``), or of the named field only."""
    model, _ = _unwrap(model)
    if not _is_model(model):
        return []
    found = []
    for name, info in model.model_fields.items():
        values = get_args(info.annotation) if get_origin(info.annotation) is Literal else ()
        if values and (name == field or (field is None and len(values) == 1)):
            found += [str(v) for v in values]
    return found


def _named_by(part: Any, member: Any) -> bool:
    """True when ``part`` of an error path is the tag pydantic gives to this member of a union."""
    if not isinstance(part, str):
        return False
    member, _ = _unwrap(member)
    name = "literal" if get_origin(member) is Literal else getattr(get_origin(member) or member, "__name__", "")
    if part == name or part in _tags(member):
        return True
    wrapped = "[" in part or "(" in part or part.startswith("constrained-")  # "function-after[check(), Material]"
    return bool(name) and wrapped and re.search(rf"\b{re.escape(name)}\b", part) is not None


def join(path: str, part: Any) -> str:
    """``("loads", 0, "vector")`` one step at a time: ``loads[0].vector``."""
    return f"{path}[{part}]" if isinstance(part, int) else f"{path}.{part}" if path else str(part)


def _follow(tp: Any, metadata: tuple[Any, ...], loc: Sequence[Any], path: str, field: FieldInfo | None, inside: bool = False) -> Place | None:
    tp, metadata = _unwrap(tp, metadata)
    if not loc:
        return Place(path, tp, metadata, field, inside)
    head, rest = loc[0], loc[1:]
    if _is_model(tp):
        info = tp.model_fields.get(head) or next((f for f in tp.model_fields.values() if head in (f.alias, f.validation_alias)), None)
        return None if info is None else _follow(info.annotation, tuple(info.metadata), rest, join(path, head), info)
    members = _members(tp)
    if members:
        tries = [_follow(m, (), rest, path, field, inside) for m in members if _named_by(head, m)]
        tries += [_follow(m, (), loc, path, field, inside) for m in members]
        if isinstance(head, str) and ("[" in head or "(" in head):
            # pydantic's own label of a choice inside a choice ("tagged-union[FacesById,...]"): the path goes on after it
            tries.append(_follow(tp, metadata, rest, path, field, inside))
        return next((p for p in tries if p is not None), None)
    origin, args = get_origin(tp), get_args(tp)
    item = None
    if origin is tuple and args and isinstance(head, int):
        item = args[0] if args[-1] is Ellipsis else args[head] if head < len(args) else None
    elif origin in _SEQUENCES and args and isinstance(head, int):
        item = args[0]
    elif isinstance(origin, type) and issubclass(origin, Mapping) and len(args) == 2:
        item = args[1]
    return None if item is None else _follow(item, (), rest, join(path, head), field, True)


def find(model: type[BaseModel] | None, loc: Iterable[Any]) -> Place | None:
    """The field at a pydantic error path, or None when the path leaves the types (a field that does not exist)."""
    return None if model is None else _follow(model, (), list(loc), "", None)


def plain_path(model: type[BaseModel] | None, loc: Iterable[Any]) -> str:
    """The path as the caller wrote it: ``loads[0].vector[2]``. What cannot be followed keeps every part but pydantic's own."""
    parts = list(loc)
    for n in range(len(parts), -1, -1):  # the last part of a refused field has no type: follow what comes before it
        place = find(model, parts[:n])
        if place is not None:
            path = place.path
            break
    else:
        path, n = "", 0
    for part in parts[n:]:
        if not (isinstance(part, str) and ("[" in part or "(" in part)):
            path = join(path, part)
    return path


# --------------------------------------------------------------------------- what a field takes


def _quantity(tp: Any, metadata: tuple[Any, ...] = ()) -> tuple[str, str] | None:
    """(SI unit, example) of a quantity type, also when it is one member of a union."""
    tp, metadata = _unwrap(tp, metadata)
    for item in metadata:
        if isinstance(item, WithJsonSchema) and isinstance(item.json_schema, dict):
            match = _QUANTITY.search(str(item.json_schema.get("description", "")))
            if match:
                return match["unit"], match["example"]
    return next((q for q in map(_quantity, _members(tp)) if q), None)


def quantity_at(model: type[BaseModel] | None, loc: Iterable[Any]) -> tuple[str, str] | None:
    """(SI unit, example) of the quantity at an error path: ``("N*m", "12 N*m")`` for a component of a moment."""
    place = find(model, loc)
    return None if place is None else _quantity(place.type, place.metadata)


def _type_description(tp: Any, metadata: tuple[Any, ...] = ()) -> str | None:
    """What a type says of itself: the text of a quantity, or the first lines of a model."""
    tp, metadata = _unwrap(tp, metadata)
    for item in metadata:
        if isinstance(item, WithJsonSchema) and isinstance(item.json_schema, dict) and item.json_schema.get("description"):
            return str(item.json_schema["description"])
    if _is_model(tp):
        return cleandoc(tp.__doc__ or "") or None
    members = _members(tp)
    return _type_description(members[0]) if len(members) == 1 else None


def field_description(model: type[BaseModel] | None, loc: Iterable[Any]) -> str | None:
    """What the input schema says about the field at an error path: its description, or that of its type (a quantity, a model)."""
    place = find(model, loc)
    if place is None:
        return None
    own = place.field.description if place.field is not None else None
    kind = _type_description(place.type, place.metadata)
    return (kind or own) if place.inside else (own or kind)


def first_sentence(text: str) -> str:
    """The first sentence of a description, for a hint: "Element size. Default: ..." gives "Element size."."""
    return _SENTENCE_END.split(" ".join(text.split()), maxsplit=1)[0]


def force_note(unit: str, message: str) -> str:
    """For a force given in a unit of mass: the unit that was meant. Else nothing."""
    refused = _REFUSED_TEXT.match(message)
    words = refused[1].split() if refused and unit == "N" else []
    meant = _MASS_FOR_FORCE.get(words[-1].lstrip("-+.0123456789").lower()) if words else None
    return f"; for the weight of a mass write '{meant}'" if meant else ""


def _value_example(tp: Any, metadata: tuple[Any, ...], first: bool) -> str:
    """One value of a list, as JSON in single quotes: the example of a quantity first, then zeros."""
    tp, _ = _unwrap(tp)
    quantity = _quantity(tp, metadata)
    if quantity:
        return f"'{quantity[1]}'" if first else "0"
    if tp in (int, float):
        return "1" if first else "0"
    if get_origin(tp) is Literal:
        return repr(get_args(tp)[0])
    return "..." if tp is not str else "'...'"


def _shape(tp: Any) -> str | None:
    """What a list or tuple type takes: "3 values in a list, such as ['500 N', 0, 0]"."""
    tp, _ = _unwrap(tp)
    for member in _members(tp):
        if get_origin(member) in (tuple, *_SEQUENCES):
            tp = member
    origin, args = get_origin(tp), get_args(tp)
    if origin is tuple and args and args[-1] is not Ellipsis:
        values = [_value_example(*_unwrap(a), first=i == 0) for i, a in enumerate(args)]
        return f"{len(args)} values in a list, such as [{', '.join(values)}]"
    if origin in (tuple, *_SEQUENCES) and args:
        return f"a list, such as [{_value_example(*_unwrap(args[0]), first=True)}]"
    return None


def _one_model(tp: Any) -> Any:
    """The model a type stands for: itself, or the only model of a field that may be left out (``ModalOptions | None``)."""
    tp, _ = _unwrap(tp)
    if _is_model(tp):
        return tp
    members = _members(tp)
    return _one_model(members[0]) if len(members) == 1 else None


def field_names(tp: Any) -> list[str]:
    """The fields of a model as a caller writes them, also behind a field that may be left out; nothing for any other type."""
    model = _one_model(tp)
    return [info.alias or name for name, info in model.model_fields.items()] if model is not None else []


def example(tp: Any, metadata: tuple[Any, ...] = (), *, tag: str | None = None, first: bool = True) -> Any:
    """A value of a type as a caller could write it: a model with its kind and the fields that must be given, a quantity as
    text with its unit (then zeros, in a vector), "..." where only the caller knows. ``tag`` picks the kind of a choice."""
    tp, metadata = _unwrap(tp, metadata)
    quantity = _quantity(tp, metadata)
    if quantity:
        return quantity[1] if first else 0
    if _is_model(tp):
        return {info.alias or name: example(info.annotation, tuple(info.metadata)) for name, info in tp.model_fields.items()
                if info.is_required() or (get_origin(info.annotation) is Literal and len(get_args(info.annotation)) == 1)}
    members = _members(tp)
    if members:
        return example(next((m for m in members if tag in _tags(m)), members[0]))
    origin, args = get_origin(tp), get_args(tp)
    if origin is Literal:
        return args[0]
    if origin is tuple and args and args[-1] is not Ellipsis:
        return [example(a, first=i == 0) for i, a in enumerate(args)]
    if origin in (tuple, *_SEQUENCES) and args:
        return [example(args[0])]
    if tp in (int, float):
        return 1 if first else 0
    return "..."


def kind_example(model: type[BaseModel] | None, loc: Iterable[Any], message: str) -> str | None:
    """For pydantic's ``message`` about a missing or unknown kind: one entry as a caller could write it, of the kind whose
    name is nearest to the one given, else of the first. None for any other message.

    Only an entry that the type takes is shown: a kind with a rule between its fields (one of ux, uy and uz) gives way to
    the next kind."""
    place, named, refused = find(model, loc), _DISCRIMINATOR.search(message), _REFUSED_TAG.search(message)
    name = (named[1] or named[2]) if named else None
    tags = [t for m in _members(place.type) for t in _tags(m, name)] if place and name else []
    near = difflib.get_close_matches(refused[1], tags, n=1) if refused and tags else []
    for tag in dict.fromkeys([*near, *tags]):
        entry = example(place.type, tag=tag)
        try:
            TypeAdapter(place.type).validate_python(entry)
        except ValidationError:
            continue
        return f"an entry looks like {entry}"
    return None


def _listed(names: Iterable[str]) -> str:
    return ", ".join(dict.fromkeys(names))


# --------------------------------------------------------------------------- one problem in words


def explain(model: type[BaseModel] | None, loc: Iterable[Any], kind: str, message: str) -> str:
    """pydantic's ``message`` for an error of type ``kind``, or a plain sentence where pydantic's says too little."""
    loc = list(loc)
    if kind in ("union_tag_not_found", "union_tag_invalid"):
        place, named, refused = find(model, loc), _DISCRIMINATOR.search(message), _REFUSED_TAG.search(message)
        name = (named[1] or named[2]) if named else None
        allowed = _listed(t for m in _members(place.type) for t in _tags(m, name)) if place and name else ""
        if allowed and refused:
            return f"'{name}' is '{refused[1]}'; it must be one of: {allowed}"
        if allowed:
            return f"'{name}' is missing; give the whole entry, with '{name}' as one of: {allowed}"
    if kind in ("tuple_type", "list_type", "set_type", "frozen_set_type"):
        place = find(model, loc)
        shape = _shape(place.type) if place else None
        if shape:
            return f"needs {shape}"
    if kind == "missing" and loc and isinstance(loc[-1], int):
        place = find(model, loc[:-1])
        shape = _shape(place.type) if place else None
        if shape:
            return f"value {loc[-1] + 1} is missing; the field needs {shape}"
    if kind in ("model_type", "model_attributes_type", "extra_forbidden"):
        place = find(model, loc if kind != "extra_forbidden" else loc[:-1])
        fields = field_names(place.type) if place else []
        if fields and kind == "extra_forbidden":
            near = difflib.get_close_matches(str(loc[-1]), fields, n=2)  # two: 'ambient_temperature' is near the air's and the surroundings'
            message += f"; did you mean {' or '.join(repr(n) for n in near)}?" if near else ""
            # the hint lists the command's own arguments; a field further in has nobody else to name its neighbours
            return message if len(loc) == 1 else f"{message}{'' if near else ';'} the fields here are: {_listed(fields)}"
        if fields:
            return f"needs an object with the fields: {_listed(fields)}"
    return message
