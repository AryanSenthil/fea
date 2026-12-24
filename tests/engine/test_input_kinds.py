"""true where a number is asked, 'nan' against a bound, and what an input schema lists as required (fourth fix round)."""

import pytest
from pydantic import BaseModel, ConfigDict, Field

from fea.core.errors import InputError
from fea.engine.registry import (
    REGISTRY,
    CommandSpec,
    command_schemas,
    get_command,
    input_schema,
    load_commands,
    validate_args,
)


class Inner(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    count: int = 1
    scale: float = Field(1.0, alias="scaleFactor")
    flag: bool = False


class KindsIn(BaseModel):
    limit: int = Field(10, ge=1, le=1000, description="Most rows to return.")
    seconds: float = Field(0.0, ge=0, le=3600)
    wait: bool = False
    either: bool | int = 0
    inner: Inner = Inner()
    rows: list[Inner] = []
    sizes: list[float] = []
    named: dict[str, float] = {}


SPEC = CommandSpec(name="kinds.take", summary="takes numbers and flags", input_model=KindsIn, output_model=None, handler=lambda ctx, args: None)


def refused(spec, args):
    with pytest.raises(InputError) as caught:
        validate_args(spec, args)
    return caught.value


@pytest.mark.parametrize(("args", "field", "word"), [
    ({"limit": True}, "limit", "true"),  # before the fix: read as limit 1
    ({"seconds": True}, "seconds", "true"),
    ({"seconds": False}, "seconds", "false"),
    ({"inner": {"count": True}}, "inner.count", "true"),
    ({"inner": {"scaleFactor": True}}, "inner.scaleFactor", "true"),
    ({"inner": {"scale": False}}, "inner.scale", "false"),  # by its name, where the field has an alias
    ({"rows": [{"count": 2}, {"count": True}]}, "rows[1].count", "true"),
    ({"sizes": [1.5, True]}, "sizes[1]", "true"),
    ({"named": {"a": True}}, "named.a", "true"),
])
def test_true_or_false_where_a_number_is_asked_is_refused(args, field, word):
    error = refused(SPEC, args)
    assert error.message == f"{field}: Input should be a number, not {word}"
    (problem,) = error.details["errors"]
    assert problem["type"] == "bool_for_number" and problem["field"] == field and problem["input"] is (word == "true")


def test_every_boolean_read_as_a_number_is_named_at_once_and_a_field_gets_its_hint():
    error = refused(SPEC, {"limit": True, "sizes": [False], "wait": True})
    assert [p["field"] for p in error.details["errors"]] == ["limit", "sizes[0]"]
    assert error.hint == "'limit' takes: Most rows to return."


def test_true_stays_true_where_a_flag_is_asked():
    model = validate_args(SPEC, {"wait": True, "either": True, "inner": {"flag": True}, "limit": 3, "sizes": [1, 2.5]})
    assert model.wait is True and model.either is True and model.inner.flag is True and model.limit == 3
    assert validate_args(SPEC, KindsIn(limit=2)).limit == 2  # a model that was validated before is taken as it is


def _numeric(prop, defs):
    kinds = set()
    for node in (prop, *prop.get("anyOf", [])):
        node = defs.get(node["$ref"].rsplit("/", 1)[-1], {}) if "$ref" in node else node
        if isinstance(node.get("type"), str):
            kinds.add(node["type"])
    return bool(kinds & {"integer", "number"}) and "boolean" not in kinds


def test_no_command_reads_true_as_a_number():
    """Every numeric argument of every real command whose other arguments are easy to fill in (the checker found
    limit, offset, threads, steps, seconds, deformation_scale and expect_revision taking true for 1: 27 cases)."""
    load_commands()
    refused_as_boolean: set[str] = set()
    tried = 0
    for name, spec in sorted(REGISTRY.items()):
        if name.startswith(("etest.", "kinds.")):
            continue
        schema = input_schema(spec.input_model)
        base = dict.fromkeys(schema.get("required", []), "geo_1")
        try:
            validate_args(spec, base)
        except InputError:
            continue  # its required arguments need more than a word
        for key, prop in schema.get("properties", {}).items():
            if key in base or not _numeric(prop, schema.get("$defs", {})):
                continue
            tried += 1
            error = refused(spec, {**base, key: True})  # before the fix: accepted, 46 times
            if [p["type"] for p in error.details["errors"]] == ["bool_for_number"]:
                refused_as_boolean.add(key)
    assert tried >= 40
    assert {"limit", "offset", "threads", "steps", "seconds", "deformation_scale", "expect_revision"} <= refused_as_boolean


# ----------------------------------------------------------------------------- 'nan' against a bound
@pytest.mark.parametrize("value", ["nan", "NaN", "-inf", "1e999", float("nan"), float("inf")])
def test_a_number_that_is_not_finite_is_told_so_and_not_the_bound_it_fails(value):
    load_commands()
    error = refused(get_command("system.sleep"), {"seconds": value})
    # before the fix, for the text 'nan': "seconds: Input should be less than or equal to 3600"
    assert error.message == "seconds: Input should be a finite number"
    assert error.details["errors"][0]["type"] == "finite_number"


def test_a_number_outside_its_bound_is_still_told_the_bound():
    load_commands()
    assert refused(get_command("system.sleep"), {"seconds": 4000}).message == "seconds: Input should be less than or equal to 3600"
    assert "greater than or equal to 1" in refused(SPEC, {"limit": 0}).message


# ----------------------------------------------------------------------------- required, as the command uses it
def test_the_input_schema_lists_as_required_only_what_the_command_cannot_do_without():
    load_commands()
    fields = get_command("results.fields")
    assert fields.input_model.model_json_schema()["required"] == ["result_id"]  # the model's own list: for the command line
    validate_args(fields, {})  # and yet it runs without one
    assert "required" not in input_schema(fields.input_model)  # before the fix MCP was told result_id is required
    assert "required" not in command_schemas(fields)[0] and "required" not in command_schemas(fields, titles=False)[0]
    assert input_schema(get_command("geometry.faces").input_model)["required"] == ["geometry_id"]
    for name, spec in REGISTRY.items():
        needed = {key for key, info in spec.input_model.model_fields.items() if info.is_required()}
        listed = set(input_schema(spec.input_model).get("required", []))
        assert listed <= needed | {info.alias for info in spec.input_model.model_fields.values()}, name
        assert len(listed) == len(needed), name
