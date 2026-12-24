"""What each interface says about wrong arguments: the unit of the very field that was wrong, the kinds that exist, the shape
a value has. The same mistake through the command line, HTTP and MCP."""

import asyncio
import types
from typing import Annotated, Any, Literal, Union, get_args, get_origin

import pytest
from fastapi.testclient import TestClient
from fastmcp import Client
from pydantic import BaseModel, Field, TypeAdapter, ValidationError, WithJsonSchema

from fea.cli import main
from fea.core.errors import InputError
from fea.core.materials import Material
from fea.core.study import StudySpec
from fea.core.workspace import Workspace
from fea.engine import problems
from fea.engine.local import LocalEngine
from fea.engine.registry import REGISTRY, input_error, load_commands
from fea.interfaces import http, mcp
from fea.interfaces.cli import input_error_from_validation

load_commands()
TOKEN = "t" * 40
FACE = {"by": "id", "ids": [4]}


def update(load: dict[str, Any]) -> dict[str, Any]:
    return {"study_id": "study_1", "add": {"loads": [load]}}


@pytest.fixture(scope="module")
def ask(tmp_path_factory):
    """``ask(interface, args)``: (message, hint) for ``study.update`` with these arguments, or for another command."""
    engine = LocalEngine(Workspace(tmp_path_factory.mktemp("ws")))
    web = TestClient(http.create_app(engine, token=TOKEN, allowed_hosts=["testserver"]), headers={"Authorization": f"Bearer {TOKEN}"})
    server = mcp.create_mcp(engine)

    async def tool(name, args):
        async with Client(server) as client:
            return await client.call_tool(name, args, raise_on_error=False)

    def asked(interface: str, args: dict[str, Any], command: str = "study.update") -> tuple[str, str]:
        if interface == "http":
            error = web.post(f"/api/commands/{command}", json=args).json()["error"]
            return error["message"], error.get("hint") or ""
        if interface == "engine":
            with pytest.raises(InputError) as refused:
                engine.call(command, args)
            return refused.value.message, refused.value.hint or ""
        if interface == "mcp":
            result = asyncio.run(tool(command.replace(".", "_"), args))
            assert result.is_error
            message, _, hint = result.content[0].text.partition("\nhint: ")
            return message, hint
        with pytest.raises(ValidationError) as info:
            REGISTRY["study.update"].input_model.model_validate(args)
        error = input_error_from_validation(info.value, model=REGISTRY["study.update"].input_model, command="study.update",
                                            flags={"study_id": "--study-id", "add": "--add"})
        return error.message, error.hint

    yield asked
    engine.close()


INTERFACES = pytest.mark.parametrize("interface", ["cli", "http", "mcp"])


@INTERFACES
def test_the_hint_has_the_unit_of_the_nested_field(ask, interface):
    message, hint = ask(interface, update({"kind": "force", "faces": FACE, "vector": [0, 0, "3 mm"]}))
    assert "'3 mm'" in message and "'500 N'" in hint and "'2 mm'" not in hint
    message, hint = ask(interface, update({"kind": "moment", "faces": FACE, "vector": [0, 0, "3 N"]}))
    assert "'12 N*m'" in hint and "'500 N'" not in hint
    message, hint = ask(interface, update({"kind": "pressure", "faces": FACE, "magnitude": "3 mm"}))
    assert "Pa" in hint and "mm" not in hint
    message, hint = ask(interface, update({"kind": "force", "faces": FACE, "vector": [0, 0, "3 lb"]}))
    assert "write 'lbf'" in hint


@INTERFACES
def test_a_missing_or_unknown_kind_names_the_kinds_that_exist(ask, interface):
    message, _ = ask(interface, update({"faces": FACE, "vector": [0, 0, 1]}))
    assert "'kind' is missing" in message and "force, pressure, moment, gravity" in message
    assert "discriminator" not in message and "tag" not in message
    message, _ = ask(interface, update({"kind": "wind", "faces": FACE}))
    assert "'kind' is 'wind'" in message and "force, pressure, moment, gravity" in message


@INTERFACES
def test_a_wrong_shape_shows_the_right_one(ask, interface):
    for vector in ("500 N", 500, {"z": 500}):
        message, _ = ask(interface, update({"kind": "force", "faces": FACE, "vector": vector}))
        assert "3 values in a list, such as ['500 N', 0, 0]" in message and "tuple" not in message
    message, _ = ask(interface, update({"kind": "force", "faces": FACE, "vector": [0, 0]}))
    assert "value 3 is missing" in message and "['500 N', 0, 0]" in message


@INTERFACES
def test_a_mistyped_field_inside_a_piece_is_named_with_the_right_ones(ask, interface):
    message, _ = ask(interface, update({"kind": "force", "faces": FACE, "vector": [0, 0, 1], "vektor": 1}))
    assert "did you mean 'vector'?" in message and "faces" in message


# --------------------------------------------------------------------------- a whole study, checked inside the command


def whole(**pieces: Any) -> dict[str, Any]:
    return {"study": {"name": "bracket", "type": "static", "materials": [{"material": "steel"}], **pieces}}


@pytest.mark.parametrize("interface", ["engine", "http", "mcp"])
def test_a_whole_study_gets_the_hints_of_the_field_that_was_wrong(ask, interface):
    def said(**pieces: Any) -> tuple[str, str]:
        return ask(interface, whole(**pieces), "study.create")

    message, hint = said(loads=[{"kind": "force", "faces": FACE, "vector": [0, 0, "-50 lb"]}])
    assert "'-50 lb'" in message and "'500 N'" in hint and "write 'lbf'" in hint and "2 mm" not in hint
    message, hint = said(loads=[{"kind": "moment", "faces": FACE, "vector": [0, 0, "3 N"]}])
    assert "'12 N*m'" in hint
    message, hint = said(loads=[{"kind": "force", "faces": FACE, "vector": "500 N"}])
    assert "3 values in a list, such as ['500 N', 0, 0]" in message and "tuple" not in message
    message, hint = said(loads=[{"faces": FACE, "vector": [0, 0, 1]}])
    assert "'kind' is missing" in message and "force, pressure, moment, gravity" in message
    assert "discriminator" not in message and "A total force" not in hint  # which is what the first kind says of itself
    message, hint = said(solver={"tolerance": "small"})
    assert hint.startswith("'solver.tolerance' takes: Relative residual") and "Default" not in hint  # the first sentence only
    message, hint = said(lods=[])
    assert "did you mean 'loads'?" in message
    assert "the fields of the study are" in hint and "supports" in hint and "arguments of" not in hint


# --------------------------------------------------------------------------- every refused input has a hint


@pytest.mark.parametrize("interface", ["engine", "mcp"])
def test_a_wrong_field_in_a_group_that_may_be_left_out_names_the_fields_of_that_group(ask, interface):
    """modal, add, solver and environment are arguments of study.update that may be left out ("ModalOptions | None"). The
    walk stopped at such a type: no hint at all, and no word on the right name."""
    message, hint = ask(interface, {"study_id": "study_1", "modal": {"n_modes": 0}})
    # the meaning of the field where the contract gives one (it came during this round), else the fields beside it
    assert "modal.n_modes: Input should be" in message
    assert hint.startswith("'modal.n_modes' takes: ") or hint == "the fields of 'modal' are [n_modes, min_frequency, max_frequency]"
    message, hint = ask(interface, {"study_id": "study_1", "add": {"lods": []}})
    assert "add.lods: " in message and "did you mean 'loads'?" in message
    assert hint.startswith("the fields of 'add' are [materials, supports, loads, ")
    message, hint = ask(interface, {"study_id": "study_1", "solver": {"fidelity": "quick"}})
    assert "solver.fidelity: " in message and hint.startswith("the fields of 'solver' are [backend, device, precision, ")
    # a radiation condition calls it ambient_temperature; the surroundings of a cooling study have two temperatures
    message, hint = ask(interface, {"study_id": "study_1", "environment": {"ambient_temperature": 300}})
    assert "environment.ambient_temperature: " in message
    assert "did you mean 'air_temperature' or 'surroundings_temperature'?" in message
    assert hint.startswith("the fields of 'environment' are [air_temperature, ") and "surroundings_temperature" in hint


@pytest.mark.parametrize("interface", ["cli", "http"])
def test_the_interfaces_with_a_hint_of_their_own_name_the_right_field_in_the_message(ask, interface):
    message, hint = ask(interface, {"study_id": "study_1", "environment": {"ambient_temperature": 300}})
    assert "did you mean 'air_temperature' or 'surroundings_temperature'?" in message and "the fields here are: air_temperature, " in message and hint
    message, hint = ask(interface, {"study_id": "study_1", "add": {"lods": []}})
    assert "did you mean 'loads'?" in message and "supports" in message and hint
    message, hint = ask(interface, {"study_id": "study_1", "solver": {"fidelity": "quick"}})
    assert "the fields here are: backend, device, precision, " in message and hint


@pytest.mark.parametrize("interface", ["engine", "http", "mcp"])
def test_a_wrong_kind_in_a_whole_study_shows_an_entry_of_a_kind_that_exists(ask, interface):
    """The list of a whole study has no description of its own, so there was no hint: now one entry as it is written."""
    force = "an entry looks like {'kind': 'force', 'faces': {'by': 'id', 'ids': [1]}, 'vector': ['500 N', 0, 0]}"
    for load in ({"kind": "push"}, {"faces": FACE, "vector": [0, 0, 1]}, {"kind": "forse", "faces": FACE}):
        message, hint = ask(interface, whole(loads=[load]), "study.create")
        assert "loads[0]: 'kind' is" in message and "force, pressure, moment, gravity" in message
        assert hint == force
    _, hint = ask(interface, whole(loads=[{"kind": "moments", "faces": FACE}]), "study.create")  # the nearest kind, not the first
    assert hint == "an entry looks like {'kind': 'moment', 'faces': {'by': 'id', 'ids': [1]}, 'vector': ['12 N*m', 0, 0]}"
    _, hint = ask(interface, whole(thermal=[{"kind": "convect", "faces": FACE}]), "study.create")
    assert hint.startswith("an entry looks like {'kind': 'convection', 'faces': {'by': 'id', 'ids': [1]}, 'coefficient': '25 W/(m^2*K)', ")
    _, hint = ask(interface, whole(supports=[{"kind": "fixed", "faces": {"by": "colour"}}]), "study.create")
    assert hint == "an entry looks like {'by': 'id', 'ids': [1]}"


def test_an_entry_shown_in_a_hint_is_one_the_contract_takes():
    """For every kind of every piece of a study: the entry validates, or a kind with a rule between its fields gives way."""
    shown = 0
    for name in ("supports", "loads", "thermal"):
        item = get_args(StudySpec.model_fields[name].annotation)[0]  # Annotated[Fixed | Displacement | ..., the tag]
        kinds = [get_args(member.model_fields["kind"].annotation)[0] for member in get_args(get_args(item)[0])]
        assert len(kinds) >= 4, name
        for kind in kinds:
            said = f"Input tag '{kind}x' found using 'kind' does not match any of the expected tags"
            hint = problems.kind_example(StudySpec, [name, 0], said)
            assert hint and hint.startswith("an entry looks like {'kind': "), (name, kind)
            entry = problems.example(item, tag=kind)
            try:
                TypeAdapter(item).validate_python(entry)
            except ValidationError:  # edge_displacement needs one of ux, uy, uz, which no type says
                assert str(entry) not in hint, (name, kind)
            else:
                assert hint == f"an entry looks like {entry}", (name, kind)
                shown += 1
    assert shown >= 15
    assert problems.kind_example(StudySpec, ["supports", 0], "Input tag 'edge_displacment' found using 'kind' does not match any") \
        == "an entry looks like {'kind': 'fixed', 'faces': {'by': 'id', 'ids': [1]}}"
    assert problems.kind_example(StudySpec, ["modal", "n_modes"], "Input should be greater than or equal to 1") is None


def test_every_refused_argument_of_a_study_command_has_a_hint(ask):
    """The cases of the replay, through the engine: none is without a hint, and none speaks of pydantic."""
    cases = [
        ("study.update", {"study_id": "study_1", "modal": {"n_modes": 0}}),
        ("study.update", {"study_id": "study_1", "add": {"lods": []}}),
        ("study.update", {"study_id": "study_1", "solver": {"fidelity": "quick"}}),
        ("study.update", {"study_id": "study_1", "environment": {"ambient_temperature": 300}}),
        ("study.update", {"study_id": "study_1", "add": {"loads": [{"kind": "force", "faces": FACE}]}}),
        ("study.update", {"study_id": "study_1", "solver": {"extra": {"a": float("nan")}}}),
        ("study.create", whole(loads=[{"kind": "push"}])),
        ("study.create", whole(loads=[{"faces": FACE, "vector": [0, 0, 1]}])),
        ("study.create", whole(modal={"n_modes": 0})),
        ("study.create", whole(environment={"ambient_temperature": 300})),
        ("study.create", whole(contacts=[{"kind": "glued"}])),
    ]
    for command, args in cases:
        message, hint = ask("engine", args, command)
        assert message and hint, (command, args, message)
        assert "pydantic" not in f"{message} {hint}".lower() and "None" not in hint


def test_the_command_line_says_the_same_about_a_whole_study(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("FEA_WORKSPACE", str(tmp_path / "ws"))
    study = "{'name': 'x', 'type': 'static', 'materials': [], 'loads': [{'kind': 'force', 'faces': {'by': 'id', 'ids': [1]}, 'vector': [0, 0, '-50 lb']}]}"
    assert main(["--local", "study", "create", "--study", study, "--output", "text"]) == 2
    err = capsys.readouterr().err
    assert "'500 N'" in err and "write 'lbf'" in err and "2 mm" not in err


def test_a_material_given_in_full_names_the_unit_of_its_own_fields(tmp_path):
    engine = LocalEngine(Workspace(tmp_path / "ws"))
    out = engine.call("materials.check", {"material": {"name": "x", "youngs_modulus": "3 mm", "poisson_ratio": 0.3, "density": 1000}})
    assert not out.valid and out.problems[0].field == "youngs_modulus" and "'200 GPa'" in out.problems[0].hint
    engine.close()


def test_the_command_line_names_the_option_and_the_path_as_written(capsys):
    assert main(["study", "update", "study_1", "--add", "{'loads': [{'kind': 'force', 'faces': {'by': 'all'}, 'vector': [0, 0, '3 mm']}]}"]) == 2
    err = capsys.readouterr().err
    assert "add.loads[0].vector[2]: '3 mm'" in err and "give 'loads[0].vector[2]' in --add as a number in N" in err
    assert main(["mesh", "generate", "geo_1", "--size", "3 N"]) == 2
    assert "hint: give --size as a number in m" in capsys.readouterr().err
    assert main(["mesh", "generate", "--json", "{'geometry_id': 'geo_1', 'size': '3 N'}"]) == 2
    assert "hint: give --size as a number in m" in capsys.readouterr().err  # given with --json, it still is that option


# --------------------------------------------------------------------------- every quantity of every command


def quantity_sites(tp: Any, metadata: tuple = (), stack: tuple = ()):
    """(steps to the field, unit, example) for every quantity in a type."""
    while get_origin(tp) is Annotated:
        metadata, tp = (*metadata, *tp.__metadata__), get_args(tp)[0]
    for item in metadata:
        if isinstance(item, WithJsonSchema) and "number in" in str(item.json_schema.get("description", "")):
            text = item.json_schema["description"]
            yield (), text.split("number in ")[1].split(",")[0], text.split("'")[1]
            return
    origin, args = get_origin(tp), get_args(tp)
    if isinstance(tp, type) and issubclass(tp, BaseModel):
        if tp not in stack:
            for name, info in tp.model_fields.items():
                yield from ((((tp, name), *p), u, e)
                            for p, u, e in quantity_sites(info.annotation, tuple(info.metadata), (*stack, tp)))
    elif origin in (Union, types.UnionType):
        for member in args:
            yield from quantity_sites(member, (), stack)
    elif origin in (list, tuple, dict) and args:
        count = 1 if origin is list or args[-1] is Ellipsis else len(args)
        step = "dict" if origin is dict else count
        yield from (((step, *p), u, e) for p, u, e in quantity_sites(args[1] if origin is dict else args[0], (), stack))


def wrong_value(steps: tuple) -> Any:
    """The smallest input that reaches the field at ``steps`` with a unit that does not exist."""
    if not steps:
        return "3 bananas"
    step, inner = steps[0], wrong_value(steps[1:])
    if step == "dict":
        return {"k": inner}
    if isinstance(step, int):
        return [inner] + [0] * (step - 1)
    model, name = step
    kinds = {n: get_args(f.annotation)[0] for n, f in model.model_fields.items() if get_origin(f.annotation) is Literal and len(get_args(f.annotation)) == 1}
    return {**kinds, name: inner}


def test_every_quantity_of_every_command_gets_a_hint_with_its_own_unit():
    checked, wrong = 0, []
    models = {name: spec.input_model for name, spec in REGISTRY.items()}
    for name, model in {**models, "a whole study": StudySpec, "a whole material": Material}.items():
        for steps, unit, example in quantity_sites(model):
            with pytest.raises(ValidationError) as info:
                model.model_validate(wrong_value(steps))
            errors = [e for e in info.value.errors(include_url=False) if "bananas" in e["msg"]]
            assert errors, (name, steps)
            only = types.SimpleNamespace(errors=lambda errors=errors, **_: errors)
            hints = {
                "cli": input_error_from_validation(only, model=model).hint,
                "http": http.validation_error(errors, model=model).hint,
                "engine and mcp": input_error(only, model).hint,
            }
            checked += 1
            wrong += [(name, errors[0]["loc"], unit, who, hint) for who, hint in hints.items()
                      if f"number in {unit}" not in hint or f"'{example}'" not in hint]
    assert checked > 200 and not wrong, wrong[:5]


# --------------------------------------------------------------------------- the walker on its own


class Ball(BaseModel):
    kind: Literal["ball"] = "ball"
    radius: float


class Box(BaseModel):
    kind: Literal["box"] = "box"
    sides: tuple[float, float]


class Toys(BaseModel):
    toys: list[Annotated[Ball | Box, Field(discriminator="kind")]] = []
    by_name: dict[str, Ball | Box] = {}
    plain: int = 0


def explained(args: dict[str, Any]) -> list[tuple[str, str]]:
    with pytest.raises(ValidationError) as info:
        Toys.model_validate(args)
    return [(problems.plain_path(Toys, e["loc"]), problems.explain(Toys, e["loc"], e["type"], e["msg"])) for e in info.value.errors()]


def test_paths_are_the_ones_the_caller_wrote():
    assert explained({"toys": [{"kind": "box", "sides": 1}]}) == [("toys[0].sides", "needs 2 values in a list, such as [1, 0]")]
    assert explained({"toys": [{"kind": "ball", "radius": "x"}]})[0][0] == "toys[0].radius"
    assert {path for path, _ in explained({"by_name": {"a": {"kind": "ball", "radius": "x"}}})} <= {"by_name.a.radius", "by_name.a.kind", "by_name.a.sides"}
    assert explained({"toys": [3]})[0][0] == "toys[0]"
    assert explained({"plain": "x"}) == [("plain", "Input should be a valid integer, unable to parse string as an integer")]


def test_a_path_that_leaves_the_types_keeps_what_was_written():
    assert problems.plain_path(Toys, ["toys", 0, "ball", "colour"]) == "toys[0].colour"
    assert problems.plain_path(None, ["a", 0, "function-after[check(), Ball]", "b"]) == "a[0].b"
    assert problems.quantity_at(Toys, ["nothing", 3]) is None


def test_the_first_sentence_of_a_description():
    first = problems.first_sentence
    assert first("Element size. Default: chosen from the size of the part.") == "Element size."
    assert first("One material, e.g. 'steel' or i.e. Iron.  More: study.update.") == "One material, e.g. 'steel' or i.e. Iron."
    assert first("Up to 0.5 mm. 'auto' picks one.") == "Up to 0.5 mm." and first("no full stop") == "no full stop"
