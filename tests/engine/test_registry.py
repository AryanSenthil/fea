"""The command registry: names, flags, the one place where wrong arguments become ``InputError``,
outputs through the output model, and schemas without generated titles."""

import importlib.util
import json
from typing import Annotated, Literal

import pytest
from pydantic import BaseModel, Field, model_validator

from fea.core.errors import FeaError, InputError, UnitError
from fea.core.units import Force, Length, Moment
from fea.core.workspace import Workspace
from fea.engine import registry
from fea.engine.registry import (
    LocalContext,
    call,
    check_output,
    command,
    command_schemas,
    drop_generated_titles,
    field_description,
    field_path,
    get_command,
    result_json,
    share_repeats,
    to_json,
    validate_args,
)

#: The commands of this module as (name, flags, handler). They are in the registry only while the tests of this module
#: run (``_the_test_commands``), so no other test module meets them, whichever is collected or run first.
_OWN_COMMANDS: list[tuple[str, dict, object]] = []


def own_command(name: str, **flags):
    """``command(name, **flags)`` for a command of this module: registered by ``_the_test_commands``, not at import."""

    def keep(fn):
        _OWN_COMMANDS.append((name, flags, fn))
        return fn

    return keep


class Empty(BaseModel):
    pass


class Load(BaseModel):
    force: Force
    face: int = Field(ge=1, description="The face the load acts on.")


class Hole(BaseModel):
    kind: Literal["hole"] = "hole"
    diameter: Length


class Slot(BaseModel):
    kind: Literal["slot"] = "slot"
    width: Length = Field(description="Width of the slot.")


class PartIn(BaseModel):
    body_id: int = Field(alias="body", description="Which body.")
    thickness: Length
    loads: list[Load] = []
    feature: Hole | Slot | None = None
    count: int | str = Field(1, description="A count, or 'auto'.")
    wall: float = Field(1.0, title="Wall thickness")


class PartOut(BaseModel):
    body_id: int = Field(alias="body")
    n_loads: int


@own_command("rtest.part", summary="Count the loads", input=PartIn, output=PartOut, read_only=True, idempotent=True)
def _part(ctx, args):
    return {"body": args.body_id, "n_loads": len(args.loads)}


@own_command("rtest.deep.name", summary="A name with two periods", input=Empty, read_only=False, exclusive=True)
def _deep(ctx, args):
    return {"ok": True}


@own_command("rtest.add", summary="Only adds a file", input=Empty, read_only=False, destructive=False)
def _add(ctx, args):
    return None


class SizeIn(BaseModel):
    nodes: int = 0


@own_command(
    "rtest.sized", summary="Big ones need the machine", input=SizeIn,
    exclusive_for=lambda a: a.nodes > 1000, gpu_for=lambda a: a.nodes > 10,
)
def _sized(ctx, args):
    return [args.nodes]


class ScaleIn(BaseModel):
    scale: float = 1.0
    factors: list[float] = []
    extra: dict = {}
    limit: float = float("inf")  # a default the command declares itself


@own_command("rtest.scale", summary="Take numbers", input=ScaleIn)
def _scale(ctx, args):
    return {"scale": args.scale}


@pytest.fixture(scope="module", autouse=True)
def _the_test_commands():
    """The commands of this module are registered for its own tests only.

    Other test folders compare what is registered with what the command modules declare and with what HTTP and MCP
    serve, and 'rtest.scale' has a default (infinity) that JSON cannot carry. Registered at import, they were there
    for every module that ran before this one.
    """
    for name, flags, fn in _OWN_COMMANDS:
        command(name, **flags)(fn)
    yield
    for name in [name for name in registry.REGISTRY if name.startswith("rtest.")]:
        del registry.REGISTRY[name]


def test_importing_this_module_registers_nothing():
    """Collected in one run with tests/interfaces, the schema tests there met 'rtest.scale' before these tests had run."""
    before = dict(registry.REGISTRY)
    spec = importlib.util.spec_from_file_location("registry_tests_read_again", __file__)
    again = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(again)  # at import it only notes its commands; registered there, this raises "registered twice"
    assert registry.REGISTRY == before
    assert [name for name, _, _ in again._OWN_COMMANDS] == [name for name, _, _ in _OWN_COMMANDS]
    assert {name for name in before if name.startswith("rtest.")} == {name for name, _, _ in _OWN_COMMANDS} and len(_OWN_COMMANDS) == 6


@pytest.fixture
def ctx(tmp_path):
    return LocalContext(Workspace(tmp_path / "ws").ensure())


# ----------------------------------------------------------------------------- names (review finding 13)
def test_review_13_a_tool_name_finds_its_command_whatever_the_number_of_periods():
    spec = get_command("rtest.deep.name")
    assert spec.tool_name == "rtest_deep_name"
    assert get_command("rtest_deep_name") is spec  # before the fix: unknown command 'rtest_deep_name'
    assert get_command("rtest_part") is get_command("rtest.part")
    with pytest.raises(InputError) as unknown:
        get_command("rtest_nope")
    assert "rtest.part" in unknown.value.hint


def test_review_13_two_commands_cannot_share_a_tool_name():
    with pytest.raises(RuntimeError, match="would both be the tool 'rtest_deep_name'"):
        command("rtest.deep_name", summary="clash", input=Empty)(lambda ctx, args: None)
    assert "rtest.deep_name" not in registry.REGISTRY
    with pytest.raises(RuntimeError, match="registered twice"):
        command("rtest.part", summary="again", input=Empty)(lambda ctx, args: None)


# ----------------------------------------------------------------------------- flags
def test_destructive_idempotent_and_exclusive_flags():
    part, add, deep, sized = (get_command(n) for n in ("rtest.part", "rtest.add", "rtest.deep.name", "rtest.sized"))
    assert (part.read_only, part.destructive, part.is_destructive, part.idempotent) == (True, None, False, True)
    assert (add.read_only, add.destructive, add.is_destructive, add.idempotent) == (False, False, False, False)
    assert (deep.read_only, deep.destructive, deep.is_destructive) == (False, None, True)  # None means "not read_only"
    with pytest.raises(RuntimeError, match="read-only, so it cannot be destructive"):
        command("rtest.contradiction", summary="x", input=Empty, read_only=True, destructive=True)(lambda ctx, args: None)
    assert deep.needs_exclusive(Empty()) is True and part.needs_exclusive(None) is False
    assert sized.needs_exclusive(SizeIn(nodes=5)) is False and sized.needs_exclusive(SizeIn(nodes=5000)) is True
    assert sized.needs_gpu(SizeIn(nodes=5)) is False and sized.needs_gpu(SizeIn(nodes=50)) is True


# ----------------------------------------------------------------------------- arguments
def test_wrong_arguments_raise_input_error_with_every_problem_in_details(ctx):
    bad = {
        "thickness": "2 bananas", "loads": [{"force": "5 N", "face": 3}, {"force": "x", "face": 0}],
        "feature": {"kind": "slot", "width": "wide"}, "count": [1], "nope": 1,
    }
    with pytest.raises(InputError) as raised:
        call("rtest.part", bad, ctx)
    err = raised.value
    assert isinstance(err, UnitError) and err.code == "unit_error"
    problems = {p["field"]: p for p in err.details["errors"]}
    assert set(problems) == {  # pydantic reports every member of a union that did not fit
        "body", "thickness", "loads[1].force", "loads[1].face", "feature.Hole.kind", "feature.Hole.diameter",
        "feature.Slot.width", "count.int", "count.str",
    }
    assert problems["body"] == {
        "field": "body", "loc": ["body"], "message": "Field required", "type": "missing", "description": "Which body.",
    }
    assert problems["loads[1].face"]["description"] == "The face the load acts on."
    assert problems["loads[1].face"]["loc"] == ["loads", 1, "face"] and problems["loads[1].face"]["input"] == 0
    assert problems["loads[1].force"]["type"] == "unit_error" and "text with units" in problems["loads[1].force"]["description"]
    assert problems["feature.Slot.width"]["description"] == "Width of the slot."  # through a union of models
    assert problems["count.int"]["description"] == "A count, or 'auto'."  # the tag of a union member is not a field
    assert "input" not in problems["count.int"]  # a list is not echoed
    assert err.message.startswith("body: Field required; thickness: unknown unit in '2 bananas'; loads[1].force: ")
    assert err.message.endswith("feature.Hole.kind: Input should be 'hole' (and 4 more)")  # five spelled out, all in details
    assert err.hint == "'body' takes: Which body."
    json.dumps(err.to_dict())


def test_field_paths_and_descriptions():
    assert field_path(("loads", 0, "force")) == "loads[0].force" and field_path(()) == "" and field_path((2, "x")) == "[2].x"
    assert field_description(PartIn, ("body",)) == "Which body."
    assert field_description(PartIn, ("loads", 3, "face")) == "The face the load acts on."
    assert field_description(PartIn, ("wall",)) is None and field_description(PartIn, ("nope",)) is None
    assert field_description(PartIn, ("loads", 0, "nope")) is None and field_description(None, ("body",)) is None


class Push(BaseModel):
    """A push."""

    kind: Literal["push"] = "push"
    vector: tuple[Force, Force] = Field(description="Total force. The components are x and y.")


class Turn(BaseModel):
    kind: Literal["turn"] = "turn"
    about: Moment

    @model_validator(mode="after")
    def _any(self):  # pydantic then names the member "function-after[_any(), Turn]" where the union has no tag
        return self


class Tuning(BaseModel, extra="forbid"):
    gain: int = Field(1, ge=1)
    gain_max: int = 9
    rate: float = 1.0


class PushIn(BaseModel):
    loads: list[Annotated[Push | Turn, Field(discriminator="kind")]] = []
    either: Push | Turn | None = None
    tuning: Tuning | None = None


@own_command("rtest.push", summary="Push it", input=PushIn)
def _push(ctx, args):
    return None


def test_a_problem_further_in_always_has_a_hint(ctx):
    def refused(name, args):
        with pytest.raises(InputError) as raised:
            call(name, args, ctx)
        return raised.value.message, raised.value.hint

    # a group that may be left out ("Tuning | None") names its fields; before, the walk stopped at such a type: no hint
    assert refused("rtest.push", {"tuning": {"gain": 0}}) == ("tuning.gain: Input should be greater than or equal to 1", "the fields of 'tuning' are [gain, gain_max, rate]")
    message, hint = refused("rtest.push", {"tuning": {"gain_min": 2}})
    assert message == "tuning.gain_min: Extra inputs are not permitted; did you mean 'gain_max' or 'gain'? the fields here are: gain, gain_max, rate"
    assert hint == "the fields of 'tuning' are [gain, gain_max, rate]"
    # a kind that does not exist: the message names the kinds, the hint shows an entry of the nearest one, or of the first
    message, hint = refused("rtest.push", {"loads": [{"kind": "pull"}]})
    assert message == "loads[0]: 'kind' is 'pull'; it must be one of: push, turn" and hint == "an entry looks like {'kind': 'push', 'vector': ['500 N', 0]}"
    assert refused("rtest.push", {"loads": [{"kind": "turns"}]})[1] == "an entry looks like {'kind': 'turn', 'about': '12 N*m'}"
    assert refused("rtest.push", {"loads": [{"vector": [1, 2]}]})[1] == "an entry looks like {'kind': 'push', 'vector': ['500 N', 0]}"
    # where the types end (a plain dict), the arguments of the command; before: no hint
    assert refused("rtest.scale", {"extra": {"a": {"b": [float("nan")]}}})[1] == "the arguments of 'rtest.scale' are: scale, factors, extra, limit"


def test_a_description_is_found_through_the_tags_of_a_union(ctx):
    assert field_description(PushIn, ("loads", 0, "push", "vector")).startswith("Total force.")  # before: None, the walk stopped at "push"
    assert "'500 N'" in field_description(PushIn, ("loads", 0, "push", "vector", 1))  # one component: what its type says
    assert "'12 N*m'" in field_description(PushIn, ("either", "function-after[_any(), Turn]", "about"))
    assert field_description(PushIn, ("loads", 0, "push")) == "A push." and field_description(PushIn, ("loads", 0)) is None
    with pytest.raises(UnitError) as raised:
        call("rtest.push", {"loads": [{"kind": "turn", "about": "3 mm"}]}, ctx)
    assert "'12 N*m'" in raised.value.hint and "2 mm" not in raised.value.hint
    with pytest.raises(InputError) as raised:
        call("rtest.push", {"loads": [{"kind": "push", "vector": 3}]}, ctx)
    assert raised.value.hint == "'loads[0].push.vector' takes: Total force."  # the first sentence


def test_the_hint_names_the_arguments_when_the_schema_says_nothing(ctx):
    with pytest.raises(InputError) as raised:
        call("rtest.sized", {"nodes": "many"}, ctx)
    assert raised.value.code == "invalid_input" and raised.value.hint == "the arguments of 'rtest.sized' are: nodes"
    assert raised.value.details["errors"][0]["input"] == "many"


def test_arguments_are_accepted_by_name_and_by_alias():
    spec = get_command("rtest.part")
    by_alias = validate_args(spec, {"body": 2, "thickness": "2 mm"})
    by_name = validate_args(spec, {"body_id": 2, "thickness": 0.002})
    assert by_alias == by_name and by_alias.thickness == pytest.approx(0.002)
    assert validate_args(spec, by_alias) is by_alias
    stored = by_alias.model_dump(mode="json", by_alias=True)
    assert stored["body"] == 2 and validate_args(spec, stored) == by_alias  # what a job stores validates again


@pytest.mark.parametrize("args, fields", [
    ({"scale": float("nan")}, ["scale"]),
    ({"scale": "nan"}, ["scale"]),
    ({"scale": "-inf"}, ["scale"]),
    ({"scale": 1e999}, ["scale"]),  # what a JSON parser makes of a number too large for a float
    ({"factors": [1.0, float("inf"), float("nan")]}, ["factors[1]", "factors[2]"]),
    ({"extra": {"a": {"b": [float("nan")]}}}, ["extra.a.b[0]"]),
    ({"limit": float("inf")}, ["limit"]),
])
def test_numbers_that_are_not_finite_are_refused(ctx, args, fields):
    with pytest.raises(InputError) as raised:
        call("rtest.scale", args, ctx)
    problems = raised.value.details["errors"]
    assert [p["field"] for p in problems] == fields
    assert all(p["type"] == "finite_number" and p["message"] == "Input should be a finite number" for p in problems)
    assert all(p["input"] in ("nan", "inf", "-inf") for p in problems)
    json.dumps(raised.value.to_dict(), allow_nan=False)
    with pytest.raises(InputError):  # a model built by the caller is checked as well
        validate_args(get_command("rtest.scale"), ScaleIn(**args))


def test_a_default_that_is_not_finite_is_the_commands_own_business(ctx):
    assert call("rtest.scale", {"scale": 2}, ctx) == {"scale": 2.0}
    assert validate_args(get_command("rtest.scale"), {}).limit == float("inf")


# ----------------------------------------------------------------------------- outputs
def test_outputs_come_back_as_the_output_model_and_are_stored_by_alias(ctx, caplog):
    out = call("rtest.part", {"body": 4, "thickness": 1.0}, ctx)
    assert isinstance(out, PartOut) and out.body_id == 4 and out.n_loads == 0
    spec = get_command("rtest.part")
    assert result_json(spec, out) == {"body": 4, "n_loads": 0}
    assert result_json(spec, {"body_id": 4, "n_loads": 2}) == {"body": 4, "n_loads": 2}
    with pytest.raises(FeaError) as wrong:
        check_output(spec, {"body": "x"})
    assert wrong.value.code == "internal_error" and "PartOut" in wrong.value.message
    incident = wrong.value.details["incident"]  # a fault of the command: an incident; the fields are in the log
    assert wrong.value.message.endswith(f"(incident {incident}); the engine log has the details")
    assert wrong.value.details == {"incident": incident, "command": "rtest.part", "output_model": "PartOut"}
    (record,) = [r for r in caplog.records if incident in r.getMessage()]
    assert "body" in str(record.exc_info[1]) and "n_loads" in str(record.exc_info[1])


def test_an_unexpected_error_is_stored_as_an_incident_and_a_typed_error_as_it_is(caplog):
    from fea.core.errors import ToolMissingError
    from fea.engine.registry import error_json, incident_error

    typed = error_json(ToolMissingError("gmsh is not installed", hint="install gmsh"))
    assert typed["code"] == "tool_missing" and typed["message"] == "gmsh is not installed" and typed["hint"] == "install gmsh"
    assert error_json(InputError("the thickness must be positive", details={"thickness": -1}))["details"] == {"thickness": -1}
    secret = r"C:\\Users\\someone\\model.step: 12 nodes at 3.5"
    stored = error_json(RuntimeError(secret), what="job job_1 (solve.static) failed unexpectedly", details={"log": "worker.log"})
    incident = stored["details"]["incident"]
    assert stored == {
        "code": "internal_error", "message": f"internal error (incident {incident}); the engine log has the details",
        "hint": "this is a fault in the engine, not a mistake in the request; report the incident id",
        "details": {"incident": incident, "log": "worker.log"},
    }
    assert len(incident) == 8 and secret not in str(stored)
    (record,) = [r for r in caplog.records if incident in r.getMessage()]
    assert record.levelname == "ERROR" and "solve.static" in record.getMessage() and str(record.exc_info[1]) == secret
    assert error_json(KeyError("x"))["details"]["incident"] != incident  # a new id each time
    other = incident_error("the lane plan is wrong", said="the engine could not start a job")
    assert other.code == "internal_error" and other.message.startswith("the engine could not start a job (incident ")
    sized = get_command("rtest.sized")
    assert call("rtest.sized", {"nodes": 3}, ctx) == [3]  # no output model: returned as it is
    assert result_json(sized, [3]) == {"value": [3]} and result_json(get_command("rtest.add"), None) is None


def test_to_json_handles_what_commands_return(tmp_path):
    import numpy as np

    data = to_json({"a": (1, 2), "p": tmp_path, "n": np.float32(1.5), "arr": np.arange(3), "m": PartOut(body=1, n_loads=2), "s": {3}})
    assert data == {"a": [1, 2], "p": str(tmp_path), "n": 1.5, "arr": [0, 1, 2], "m": {"body": 1, "n_loads": 2}, "s": [3]}
    json.dumps(data)


# ----------------------------------------------------------------------------- schemas
def test_command_schemas_can_leave_out_generated_titles():
    spec = get_command("rtest.part")
    full_in, full_out = command_schemas(spec)
    assert full_in == PartIn.model_json_schema(mode="validation") and full_out == PartOut.model_json_schema(mode="serialization")
    lean_in, lean_out = command_schemas(spec, titles=False)
    assert "title" not in lean_in and "title" not in lean_out
    props = lean_in["properties"]
    assert "title" not in props["body"] and "title" not in props["thickness"] and "title" not in props["count"]
    assert props["wall"]["title"] == "Wall thickness"  # a title somebody wrote stays
    assert all("title" not in d for d in lean_in["$defs"].values())
    assert all("title" not in p for d in lean_in["$defs"].values() for p in d.get("properties", {}).values())
    assert full_in["properties"]["body"]["title"] == "Body"  # the full schema is untouched

    def strip(node):  # the same schema with every title removed
        if isinstance(node, dict):
            return {k: strip(v) for k, v in node.items() if k != "title"}
        return [strip(v) for v in node] if isinstance(node, list) else node

    assert strip(lean_in) == strip(share_repeats(full_in)) and strip(lean_out) == strip(full_out)  # and what the input repeats is written once
    assert command_schemas(get_command("rtest.add"), titles=False)[1] is None


def test_what_a_schema_repeats_is_written_once():
    from fea.interfaces.http import schema_hash

    class Ball(BaseModel):
        radius: Length
        depth: Length = 0.001
        width: Length = Field(description="Width of the ball. A number in m, or text with units such as '2 mm'.")
        weight: Force

    full = drop_generated_titles(Ball.model_json_schema(), "Ball")
    short = share_repeats(full)
    fields = short["properties"]
    assert fields["radius"] == {"$ref": "#/$defs/quantity_m"} and fields["depth"] == {"$ref": "#/$defs/quantity_m", "default": 0.001}
    assert short["$defs"]["quantity_m"] == {k: full["properties"]["radius"][k] for k in ("anyOf", "description")}
    assert fields["width"] == full["properties"]["width"] and fields["weight"] == full["properties"]["weight"]  # its own words; used once
    assert schema_hash(short, None) == schema_hash(full, None)  # the same schema, written shorter
    assert "$defs" not in full  # the one given is left as it was


def test_the_schemas_a_client_reads_are_short_and_mean_the_same():
    from fea.interfaces.http import schema_hash

    def size(schema):
        return len(json.dumps(schema, separators=(",", ":"), ensure_ascii=False))

    written_out, short_sizes = {}, {}
    for name, spec in registry.load_commands().items():
        full, short = command_schemas(spec)[0], command_schemas(spec, titles=False)[0]
        assert schema_hash(full, None) == schema_hash(short, None), name
        written_out[name], short_sizes[name] = size(drop_generated_titles(full, spec.input_model.__name__)), size(short)
        assert short_sizes[name] <= written_out[name], name
    print("\ninput schema characters:", sum(written_out.values()), "->", sum(short_sizes.values()), "largest:", max(short_sizes, key=short_sizes.get))
    assert short_sizes["study.update"] < 0.85 * written_out["study.update"]
    assert sum(short_sizes.values()) < 0.92 * sum(written_out.values())


def test_dropping_titles_leaves_data_and_fields_called_title_alone():
    schema = {
        "title": "Doc", "type": "object",
        "properties": {
            "title": {"title": "Title", "type": "string", "default": {"title": "Title", "properties": {"x": {"title": "X"}}}},
            "x_y": {"title": "X Y", "enum": [{"title": "X Y"}]},
        },
    }
    assert drop_generated_titles(schema, "Doc") == {
        "type": "object",
        "properties": {
            "title": {"type": "string", "default": {"title": "Title", "properties": {"x": {"title": "X"}}}},
            "x_y": {"enum": [{"title": "X Y"}]},
        },
    }
    assert drop_generated_titles(schema)["title"] == "Doc"
