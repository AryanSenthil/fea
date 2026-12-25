"""Schema fingerprints: the OpenAPI document carries exactly the registry's schemas."""

import importlib
import pkgutil

import test_http_commands as shared
from pydantic import BaseModel, Field
from test_http_commands import TOKEN

from fea.engine.registry import REGISTRY
from fea.interfaces.http import (
    canonical_schema,
    create_app,
    registry_fingerprint,
    schema_fingerprint,
    schema_hash,
)

# fixtures shared with the other interface test modules
app = shared.app
engine = shared.engine
http_commands = shared.http_commands


def test_openapi_fingerprint_equals_registry_fingerprint(app):
    from_openapi = schema_fingerprint(app)
    from_registry = registry_fingerprint()
    assert set(from_openapi) == set(app.state.commands) == set(REGISTRY) - set(app.state.skipped_commands)
    assert from_openapi == {name: from_registry[name] for name in from_openapi}


def test_fingerprints_differ_between_commands(app, http_commands):
    fp = registry_fingerprint(http_commands)
    assert fp["testhttp.echo"] != fp["testhttp.status"] != fp["testhttp.render"]
    assert fp["testhttp.sleep"] != fp["testhttp.nooutput"]  # same input, one has no output model


class _Tree(BaseModel):
    title: str = Field(description="a property named title must survive")
    children: list[_Tree] = []


class _TreeChanged(BaseModel):
    title: str = Field(description="a property named title must survive")
    children: list[_TreeChanged] = []
    extra: int = 0


def test_canonical_schema_inlines_refs_and_drops_only_title_keywords():
    schema = _Tree.model_json_schema()
    canon = canonical_schema(schema)
    assert "title" in canon["properties"] and "title" not in canon
    assert canon["properties"]["title"]["description"] == "a property named title must survive"
    assert canon["properties"]["children"]["items"] == {"$recursiveRef": "_Tree"}
    assert "$defs" not in canon
    # a default value that looks like a schema is a literal and keeps its keys
    literal = canonical_schema({"type": "object", "default": {"title": "keep me"}})
    assert literal["default"] == {"title": "keep me"}


def test_schema_hash_is_stable_and_sensitive():
    a = schema_hash(_Tree.model_json_schema(), None)
    assert a == schema_hash(_Tree.model_json_schema(), None)
    assert a != schema_hash(_TreeChanged.model_json_schema(), None)
    # the same schema written with OpenAPI-style references hashes the same
    s = _Tree.model_json_schema()
    defs = s.pop("$defs", {})
    as_openapi = {"$ref": "#/components/schemas/_Tree"}
    components = {"_Tree": {k: v for k, v in s.items()}, **defs}
    assert schema_hash(as_openapi, None, defs=components) == a


def test_titles_stripped_by_fastmcp_do_not_change_the_hash():
    from fastmcp.utilities.json_schema import compress_schema
    from test_http_commands import EchoIn, EchoOut

    raw_in, raw_out = EchoIn.model_json_schema(), EchoOut.model_json_schema(mode="serialization")
    stripped_in = compress_schema(raw_in, prune_titles=True)
    stripped_out = compress_schema(raw_out, prune_titles=True)
    assert "title" not in stripped_in
    assert schema_hash(raw_in, raw_out) == schema_hash(stripped_in, stripped_out)


#: Commands the engine had when the build was finished (2026-12-23). More may come; fewer means some were lost.
FEWEST_COMMANDS = 61


def _load_real_commands() -> list[str]:
    """Import every public module of ``fea.commands``; one that does not import fails the test."""
    import fea.commands as pkg

    names = [mod.name for mod in pkgutil.iter_modules(pkg.__path__) if not mod.name.startswith("_")]
    return [importlib.import_module(f"{pkg.__name__}.{name}").__name__ for name in names]


def test_real_commands_are_served_with_identical_schemas(engine):
    """Every command of the engine gets a route whose OpenAPI schemas equal the registry's."""
    modules = _load_real_commands()
    real = sorted(n for n in REGISTRY if not n.startswith(("testhttp.", "test.")))
    assert set(modules) <= {REGISTRY[n].handler.__module__ for n in real}, "a command module registered no command"
    assert len(real) >= FEWEST_COMMANDS, real
    real_app = create_app(engine, token=TOKEN)
    assert not real_app.state.skipped_commands, real_app.state.skipped_commands
    fp = schema_fingerprint(real_app)
    assert {n: fp[n] for n in real} == registry_fingerprint(real)
