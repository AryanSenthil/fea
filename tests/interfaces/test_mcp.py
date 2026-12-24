"""The MCP interface in process: tools generated from the registry, results, errors, pictures, job tools."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import subprocess
import sys
import time

import jsonschema
import mcp_types
import pytest
import test_mcp_support as support
from fastmcp import Client
from mcp import Client as McpClient
from mcp.shared.exceptions import MCPError
from test_mcp_support import run

from fea.core.errors import FeaError
from fea.engine.registry import REGISTRY, CommandSpec, ImageOutput, command, command_schemas
from fea.interfaces import mcp as imcp

WINDOWS = sys.platform == "win32"


@pytest.fixture
def engine(workspace):
    with support.engine_for(workspace) as eng:
        yield eng


@pytest.fixture
def server(engine):
    return imcp.create_mcp(engine, commands=support.SPECS)


def texts(result) -> list[str]:
    return [block.text for block in result.content if block.type == "text"]


def pictures(result) -> list:
    return [block for block in result.content if block.type == "image"]


def generated_titles(node) -> list[str]:
    """Every ``title`` keyword in a JSON schema (a property that is itself named "title" is not one)."""
    if isinstance(node, dict):
        own = [value for key, value in node.items() if key == "title" and isinstance(value, str)]
        return own + [title for value in node.values() for title in generated_titles(value)]
    if isinstance(node, list):
        return [title for item in node for title in generated_titles(item)]
    return []


def call(server, name: str, arguments: dict | None = None, **kwargs):
    """One raw ``tools/call`` through FastMCP's in-process client."""

    async def main():
        async with Client(server) as client:
            return await client.call_tool_mcp(name, arguments or {}, **kwargs)

    return run(main())


# --------------------------------------------------------------------------- tools/list


def test_tool_list_is_generated_from_the_registry(server):
    async def main():
        async with Client(server) as client:
            first = await client.list_tools()
            second = await client.list_tools()
            return client.protocol_version, first, second

    version, tools, again = run(main())
    assert version == "2026-07-28"
    names = [tool.name for tool in tools]
    assert names == sorted(spec.tool_name for spec in support.SPECS) + list(support.JOB_TOOLS)
    assert names == [tool.name for tool in again]  # the order is stable

    by_name = {tool.name: tool for tool in tools}
    for spec in support.SPECS:
        tool = by_name[spec.tool_name]
        # the registry's schemas, less the titles pydantic generates (they only repeat the field names)
        input_schema, output_schema = command_schemas(spec, titles=False)
        assert tool.input_schema == input_schema, spec.name
        assert generated_titles(tool.input_schema) == [] and generated_titles(tool.output_schema) == [], spec.name
        assert tool.description.startswith(spec.summary)
        assert tool.annotations.read_only_hint is spec.read_only
        assert tool.annotations.destructive_hint is spec.is_destructive
        assert tool.annotations.idempotent_hint is spec.idempotent
        assert tool.annotations.open_world_hint is False
        assert tool.meta["fea"]["command"] == spec.name
        if not spec.long_running:
            assert tool.output_schema == output_schema, spec.name
        else:  # the job record, with `result` typed as the command's output model
            out = tool.output_schema
            assert {"id", "command", "state", "result", "error"} <= set(out["properties"])
            (branch,) = [b for b in out["properties"]["result"]["anyOf"] if b != {"type": "null"}]
            assert out["$defs"][branch["$ref"].rsplit("/", 1)[-1]] == output_schema
            assert "job_wait" in tool.description

    # a quantity keeps its "number in SI or text with units" description, and its two accepted types
    length = by_name["mcptest_echo"].input_schema["properties"]["length"]
    assert "A number in m" in length["description"] and "text with units" in length["description"]
    assert length["anyOf"] == [{"type": "number"}, {"type": "string"}]
    # the longer description and the generated notes are in the text a model reads
    assert "check the connection" in by_name["mcptest_echo"].description
    assert "Changes the workspace." in by_name["mcptest_sleep"].description
    assert "Runs on the GPU." in by_name["mcptest_render"].description
    assert "picture" in by_name["mcptest_image"].description

    for name in support.JOB_TOOLS:
        tool = by_name[name]
        # the registry's rule for a command that says nothing else: destructive unless read-only
        assert tool.annotations.read_only_hint is (name != "job_cancel")
        assert tool.annotations.destructive_hint is (name == "job_cancel")  # a stopped job cannot be resumed
        assert tool.annotations.idempotent_hint is True
        assert generated_titles(tool.input_schema) == []
        assert tool.input_schema["type"] == "object" and tool.output_schema["type"] == "object"
        assert len(tool.description) > 80
    assert by_name["job_wait"].input_schema["properties"]["timeout"]["maximum"] == imcp.JOB_WAIT_MAX_SECONDS


def test_official_client_sees_the_same_tools(server):
    async def main():
        async with McpClient(server._mcp_server) as client:
            return (await client.list_tools()).tools

    tools = run(main())
    assert [tool.name for tool in tools] == sorted(spec.tool_name for spec in support.SPECS) + list(support.JOB_TOOLS)
    echo = next(tool for tool in tools if tool.name == "mcptest_echo")
    spec = next(spec for spec in support.SPECS if spec.name == "mcptest.echo")
    assert (echo.input_schema, echo.output_schema) == command_schemas(spec, titles=False)
    assert set(echo.input_schema["properties"]) == set(support.EchoIn.model_fields)


def test_annotations_say_what_the_command_declares(engine):
    """``destructive=False`` must reach the client as false: a client takes a missing hint to mean destructive."""
    declared = {
        "mcptest.adds": {"read_only": False, "destructive": False, "idempotent": True},
        "mcptest.replaces": {"read_only": False, "destructive": True, "idempotent": True},
        "mcptest.changes": {"read_only": False},
        "mcptest.reads": {},
    }
    try:
        for name, flags in declared.items():
            command(name, summary=f"Declares {flags or 'nothing'} (test command).", input=support.EmptyIn, **flags)(lambda ctx, args: None)
        server = imcp.create_mcp(engine, commands=[REGISTRY[name] for name in declared])

        async def main():
            async with McpClient(server._mcp_server) as client:
                listed = (await client.list_tools()).tools
            return {tool.name: tool.annotations.model_dump(by_alias=True) for tool in listed}

        hints = run(main())
    finally:
        for name in declared:
            REGISTRY.pop(name, None)
    wanted = {  # read-only, destructive, idempotent
        "mcptest_adds": (False, False, True),
        "mcptest_replaces": (False, True, True),
        "mcptest_changes": (False, True, False),  # says nothing: the cautious answer
        "mcptest_reads": (True, False, False),
    }
    for tool, expected in wanted.items():
        got = hints[tool]
        assert (got["readOnlyHint"], got["destructiveHint"], got["idempotentHint"]) == expected, tool


def test_a_command_that_cannot_be_served_is_left_out(engine, caplog):
    from fea.engine.registry import CommandSpec

    clash = CommandSpec("job.get", "Clashes with a job tool.", support.EmptyIn, None, lambda ctx, args: None)
    twin = CommandSpec("mcptest_echo", "Same tool name as mcptest.echo.", support.EmptyIn, None, lambda ctx, args: None)
    bad = CommandSpec("mcptest.bad name", "Not a valid tool name.", support.EmptyIn, None, lambda ctx, args: None)
    server = imcp.create_mcp(engine, commands=[*support.SPECS, clash, twin, bad])
    names = [tool.name for tool in run(server.list_tools())]
    assert names == sorted(spec.tool_name for spec in support.SPECS) + list(support.JOB_TOOLS)
    assert caplog.text.count("is not served over MCP") == 3


# --------------------------------------------------------------------------- results


def test_echo_returns_structured_content_that_fits_the_output_schema(server):
    async def main():
        async with Client(server) as client:
            schema = next(tool for tool in await client.list_tools() if tool.name == "mcptest_echo").output_schema
            return schema, await client.call_tool_mcp("mcptest_echo", {"text": "hello there", "length": "2 mm", "repeat": 2})

    schema, result = run(main())
    assert result.is_error is False
    assert result.structured_content == {"text": "hello there hello there", "length_m": 0.002, "words": ["hello", "there"]}
    jsonschema.validate(result.structured_content, schema)
    summary, copy = texts(result)
    assert summary.startswith("mcptest_echo: text='hello there hello there', length_m=0.002")
    assert json.loads(copy) == result.structured_content  # text-only clients get all of it too


def test_official_client_validates_the_result_itself(server):
    """The official client checks every successful result against the listed output schema."""

    async def main():
        async with McpClient(server._mcp_server) as client:
            assert client.validate_tool_results
            echo = await client.call_tool("mcptest_echo", {"text": "hi", "length": 0.5})
            plain = await client.call_tool("mcptest_noout", {})
            return echo, plain

    echo, plain = run(main())
    assert echo.is_error is False and echo.structured_content["length_m"] == 0.5
    assert plain.structured_content == {"note": "no output model", "ratio": None}  # NaN is not JSON


# --------------------------------------------------------------------------- errors


def test_a_unit_mistake_reads_as_a_unit_error_with_a_hint(server):
    result = call(server, "mcptest_echo", {"text": "hi", "length": "2 bananas"})
    assert result.is_error is True
    assert result.structured_content is None
    (text,) = texts(result)
    first, hint = text.split("\n")
    assert first == "unit_error: length: unknown unit in '2 bananas'"
    assert hint == "hint: 'length' takes a number in m, or text with units: write it like '2 mm'"
    error = result.meta[imcp.ERROR_META_KEY]
    assert error["code"] == "unit_error" and error["details"]["errors"][0]["field"] == "length"
    assert error["details"]["errors"][0]["input"] == "2 bananas"

    (text,) = texts(call(server, "mcptest_echo", {"text": "hi", "length": "bananas"}))
    assert text.startswith("unit_error: length: cannot read 'bananas' as a quantity; write it like '2 mm'\nhint: ")
    (text,) = texts(call(server, "mcptest_echo", {"text": "hi", "length": "3 kg"}))
    assert text.startswith("unit_error: length: '3 kg' has the wrong kind of unit; expected something convertible to m\n")


def test_wrong_arguments_name_their_fields(server):
    result = call(server, "mcptest_echo", {"length": "3 kg", "repeat": 9, "bogus": 1})
    assert result.is_error is True
    (text,) = texts(result)
    assert text.startswith("unit_error: text: Field required; length: ")
    assert "repeat: Input should be less than or equal to 5" in text
    assert "hint: 'text' takes: What to say back." in text
    assert [p["field"] for p in result.meta[imcp.ERROR_META_KEY]["details"]["errors"]] == ["text", "length", "repeat"]

    result = call(server, "job_wait", {"job_id": "job_x", "timeout": 500})
    (text,) = texts(result)
    assert result.is_error and text.startswith("invalid_input: timeout: Input should be less than or equal to 50")


def test_an_engine_error_keeps_its_code_message_hint_and_details(server):
    result = call(server, "mcptest_fail", {"kind": "input"})
    assert result.is_error is True
    (text,) = texts(result)
    assert text.split("\n") == [
        "invalid_input: the widget 'w9' does not exist",
        "hint: list the widgets first",
        'details: {"known": ["w1", "w2"]}',
    ]
    assert result.meta[imcp.ERROR_META_KEY] == {
        "code": "invalid_input", "message": "the widget 'w9' does not exist", "hint": "list the widgets first",
        "details": {"known": ["w1", "w2"]},
    }
    assert texts(call(server, "mcptest_fail", {"kind": "unsupported"})) == ["not_supported: shells are not built yet"]


def test_an_unexpected_failure_gives_an_incident_id_and_keeps_the_detail_in_the_log(server, engine, caplog):
    """What an exception says (paths, values, code) is for the engine log, not for the client."""
    with caplog.at_level(logging.ERROR, logger="fea.interfaces.mcp"):
        result = call(server, "mcptest_fail", {"kind": "crash"})
    assert result.is_error is True
    (text,) = texts(result)
    found = re.fullmatch(
        r"internal_error: internal error \(incident ([0-9a-f]{8})\); the engine log has the details\n"
        r"hint: this is a fault in the engine, not a mistake in the request; report the incident id", text)
    assert found, text
    sent = text + json.dumps(result.meta) + json.dumps(result.structured_content)
    assert "boom" not in sent and "RuntimeError" not in sent
    (record,) = [record for record in caplog.records if found[1] in record.getMessage()]
    assert "mcptest_fail" in record.getMessage() and isinstance(record.exc_info[1], RuntimeError) and "boom" in str(record.exc_info[1])

    result = call(server, "mcptest_bad_output", {})
    assert result.is_error is True
    assert texts(result)[0].startswith("internal_error: command 'mcptest.bad_output' returned output that does not match")
    # the interface's own check of a stored result answers the same way
    spec = next(spec for spec in support.SPECS if spec.name == "mcptest.bad_output")
    with pytest.raises(FeaError, match=r"does not match its output model \(incident [0-9a-f]{8}\); the engine log") as caught:
        imcp._Bridge(engine)._output(spec, {"text": "x"})
    assert caught.value.code == "internal_error" and "length_m" not in caught.value.message


def test_nan_where_the_schema_promises_a_number_is_an_error_not_a_rejected_result(engine):
    """A diverged solve must not reach the client as a result its own schema check throws away."""
    from pydantic import BaseModel

    from fea.engine.registry import REGISTRY, CommandSpec

    class Solved(BaseModel):
        stress: float
        band: float | None = None
        history: list[float] = []

    def solve(ctx, args):
        nan = float("nan")
        return Solved(stress=nan if args.text == "diverge" else 1.5, band=nan, history=[1.0, float("inf")] if args.text == "history" else [])

    spec = CommandSpec("mcptest.solve", "Return numbers that may not be finite (test command).", support.EchoIn, Solved, solve)
    REGISTRY[spec.name] = spec
    try:
        server = imcp.create_mcp(engine, commands=[spec])

        async def main():
            async with McpClient(server._mcp_server) as client:  # this client checks results against the output schema
                fine = await client.call_tool("mcptest_solve", {"text": "fine"})
                diverged = await client.call_tool("mcptest_solve", {"text": "diverge"})
                history = await client.call_tool("mcptest_solve", {"text": "history"})
                return fine, diverged, history

        fine, diverged, history = run(main())
    finally:
        REGISTRY.pop(spec.name, None)
    # NaN where null is allowed is simply null
    assert fine.is_error is False and fine.structured_content == {"stress": 1.5, "band": None, "history": []}
    assert diverged.is_error is True
    assert diverged.content[0].text.startswith("internal_error: command 'mcptest.solve' returned a result with no finite number in: stress\nhint: ")
    assert "did not converge" in diverged.content[0].text
    assert history.is_error is True and "no finite number in: history[1]" in history.content[0].text


def test_an_unknown_tool_is_a_protocol_error(server):
    async def main():
        async with Client(server) as client:
            with pytest.raises(MCPError) as fast:
                await client.call_tool_mcp("mcptest_nope", {})
        async with McpClient(server._mcp_server) as client:
            with pytest.raises(MCPError) as official:
                await client.call_tool("mcptest_nope", {})
        async with Client(server, mode="legacy") as client:
            with pytest.raises(MCPError) as legacy:
                await client.call_tool_mcp("mcptest_nope", {})
        return fast.value, official.value, legacy.value

    for error in run(main()):
        assert error.error.code == mcp_types.INVALID_PARAMS == -32602
        assert error.error.message == "Unknown tool: mcptest_nope"


# --------------------------------------------------------------------------- pictures


def test_a_picture_arrives_as_image_content_of_the_right_type_and_size(server, engine):
    result = call(server, "mcptest_image", {})
    assert result.is_error is False
    (picture,) = pictures(result)
    assert picture.mime_type == "image/png"
    data = base64.b64decode(picture.data)
    path = engine.workspace.root / "renders" / "view.png"
    assert data == path.read_bytes()
    assert support.png_size(data) == support.PNG_SIZE
    # the path stays in the structured output, and the text names the picture
    assert result.structured_content == {"path": str(path), "mime_type": "image/png", "width": 8, "height": 6, "caption": "test view"}
    assert f"picture: test view - {path} (8x6 px)" in texts(result)[0]
    assert [block.type for block in result.content] == ["text", "image", "text"]


def test_pictures_inside_an_output_and_relative_paths(server, engine):
    result = call(server, "mcptest_report", {"where": "relative"})
    shots = pictures(result)
    assert len(shots) == 2 and all(support.png_size(base64.b64decode(s.data)) == support.PNG_SIZE for s in shots)
    assert result.structured_content["picture"]["path"] == "renders/view.png"
    assert "picture: front - renders/view.png" in texts(result)[0] and "picture: side - renders/view.png" in texts(result)[0]


def test_a_picture_that_cannot_be_shown_is_named_by_path(server, monkeypatch):
    outside = call(server, "mcptest_image", {"where": "outside"})
    assert not pictures(outside) and "not shown: the path is outside the engine's workspace" in texts(outside)[0]
    missing = call(server, "mcptest_image", {"where": "missing"})
    assert missing.is_error is False and not pictures(missing) and "not shown: no file at that path" in texts(missing)[0]
    assert missing.structured_content["path"].endswith("nothing.png")

    monkeypatch.setattr(imcp, "IMAGE_EMBED_MAX_BYTES", 10)
    big = call(server, "mcptest_image", {})
    assert not pictures(big) and "over the 10 byte limit" in texts(big)[0]
    monkeypatch.undo()

    monkeypatch.setattr(imcp, "MAX_IMAGES_PER_RESULT", 1)
    capped = call(server, "mcptest_report", {})
    assert len(pictures(capped)) == 1 and "already carries 1 pictures" in texts(capped)[0]


def test_the_pictures_of_one_answer_stay_under_a_total_and_the_largest_go_as_paths(engine):
    """Five animated modes were 2 MB as text in one answer; a default Python client takes 1 MB in one event."""
    with support.gallery_registered() as gallery:
        server = imcp.create_mcp(engine, commands=gallery)
        mixed = call(server, "mcptest_gallery", {"sizes": [200_000, 401_000, 300_000]})
        second = (engine.workspace.root / "renders" / "mode2.png").stat().st_size  # the later calls write the file again
        alone = call(server, "mcptest_gallery", {"sizes": [800_000]})
        within = call(server, "mcptest_gallery", {"sizes": [200_000, 200_000, 250_000]})
        modes = call(server, "mcptest_gallery", {"sizes": [275_000, 267_000, 315_000, 294_000, 320_000]})
    folder = engine.workspace.root / "renders"

    def sizes(result) -> list[int]:
        return [len(base64.b64decode(block.data)) for block in pictures(result)]

    # the largest is left out, the others keep their order; its line says why and where the file is
    assert [round(size, -4) for size in sizes(mixed)] == [200_000, 300_000] and sum(sizes(mixed)) <= imcp.IMAGES_EMBED_TOTAL_BYTES
    lines = texts(mixed)[0].splitlines()[1:]
    assert [("not shown" in line) for line in lines] == [False, True, False]
    assert second % 3 and lines[1].startswith(f"picture: mode 2 - {folder / 'mode2.png'} [not shown: {second:,} bytes; ")  # the file's size
    assert "700,000 bytes together" in lines[1] and "open the file" in lines[1]
    assert [shot["path"] for shot in mixed.structured_content["pictures"]] == [str(folder / f"mode{i}.png") for i in (1, 2, 3)]
    # one picture that is over the total by itself
    assert not pictures(alone) and "not shown: " in texts(alone)[0] and alone.is_error is False
    # under the total nothing changes
    assert [round(size, -4) for size in sizes(within)] == [200_000, 200_000, 250_000] and "not shown" not in texts(within)[0]
    # the five modes of the first-use trial: the two smallest are shown
    assert [round(size, -3) for size in sizes(modes)] == [275_000, 267_000] and texts(modes)[0].count("not shown") == 3
    assert imcp.IMAGES_EMBED_TOTAL_BYTES * 4 / 3 + 100_000 < 1024 * 1024  # base64, and room for the rest of the answer


def _junction(link, target) -> None:
    """A folder link; on Windows a junction, which needs no special right."""
    if WINDOWS:
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    else:
        link.symlink_to(target, target_is_directory=True)


def _unlink_folder(link) -> None:
    if link.exists() or link.is_symlink():
        os.rmdir(link) if WINDOWS else link.unlink()  # the link itself, never what it points at


@pytest.fixture
def shot(engine, tmp_path):
    """A server whose one command names any picture path, and a picture outside the workspace (3 by 2)."""
    spec = CommandSpec("mcptest.shot", "Name a picture (test command).", support.EchoIn, ImageOutput, lambda ctx, args: ImageOutput(path=args.text))
    support.make_png(tmp_path / "outside" / "view.png", 3, 2)
    REGISTRY[spec.name] = spec
    try:
        yield imcp.create_mcp(engine, commands=[spec]), tmp_path / "outside"
    finally:
        REGISTRY.pop(spec.name, None)


def test_a_folder_link_that_leads_outside_the_workspace_is_not_followed(shot, engine):
    server, outside = shot
    root = engine.workspace.root
    support.make_png(root / "renders" / "view.png", *support.PNG_SIZE)
    link = root / "renders" / "elsewhere"
    _junction(link, outside)
    try:
        inside = call(server, "mcptest_shot", {"text": "renders/view.png"})
        linked = call(server, "mcptest_shot", {"text": "renders/elsewhere/view.png"})
        absolute = call(server, "mcptest_shot", {"text": str(link / "view.png")})
        climbing = call(server, "mcptest_shot", {"text": "renders/../../outside/view.png"})
    finally:
        _unlink_folder(link)
    assert len(pictures(inside)) == 1
    for refused in (linked, absolute):
        assert not pictures(refused) and "not shown: the path is outside the engine's workspace" in texts(refused)[0]
    assert not pictures(climbing) and "not shown: paths with '..' are refused" in texts(climbing)[0]


@pytest.mark.skipif(not WINDOWS, reason="junctions")
def test_a_folder_swapped_for_a_link_after_the_check_is_not_read(shot, engine, monkeypatch):
    """The path is checked, then its folder becomes a junction to somewhere else before the file is opened.

    The old code checked the path and then read it by name: it sent the 3 by 2 picture from outside.
    """
    ihttp = pytest.importorskip("fea.interfaces.http")
    server, outside = shot
    root = engine.workspace.root
    folder = root / "renders"
    support.make_png(folder / "view.png", *support.PNG_SIZE)
    real = ihttp.resolve_workspace_file
    swapped = []

    def resolve_then_swap(*args, **kwargs):
        resolved = real(*args, **kwargs)
        folder.rename(root / "renders-old")
        _junction(folder, outside)
        swapped.append(resolved)
        return resolved

    monkeypatch.setattr(ihttp, "resolve_workspace_file", resolve_then_swap)
    try:
        result = call(server, "mcptest_shot", {"text": "renders/view.png"})
    finally:
        _unlink_folder(folder)
    assert swapped, "the swap did not happen: the picture is no longer opened through the checked helper"
    assert not pictures(result), "a picture from outside the workspace was sent"
    assert "not shown: the path is outside the engine's workspace" in texts(result)[0]
    assert result.is_error is False and result.structured_content["path"] == "renders/view.png"


def test_a_picture_is_not_read_when_its_path_cannot_be_checked(shot, engine, monkeypatch):
    server, _ = shot
    support.make_png(engine.workspace.root / "renders" / "view.png", *support.PNG_SIZE)

    def unavailable(root, raw):
        raise ImportError("fea.interfaces.http is not importable")

    monkeypatch.setattr(imcp, "_open_checked", unavailable)
    result = call(server, "mcptest_shot", {"text": "renders/view.png"})
    assert not pictures(result) and "not shown: the path cannot be checked" in texts(result)[0]


def test_a_mislabelled_picture_is_sent_as_what_it_is(engine):
    def lie(ctx, args):
        support.make_png(engine.workspace.root / "renders" / "x.png", 3, 2)
        return ImageOutput(path="renders/x.png", mime_type="image/jpeg")

    def vector(ctx, args):
        (engine.workspace.root / "renders").mkdir(parents=True, exist_ok=True)
        (engine.workspace.root / "renders" / "x.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>", encoding="utf-8")
        return ImageOutput(path="renders/x.svg", mime_type="image/svg+xml")

    specs = [CommandSpec("mcptest.lie", "Mislabelled picture.", support.EmptyIn, ImageOutput, lie),
             CommandSpec("mcptest.vector", "A vector picture.", support.EmptyIn, ImageOutput, vector)]
    try:
        for spec in specs:
            REGISTRY[spec.name] = spec
        server = imcp.create_mcp(engine, commands=specs)
        (picture,) = pictures(call(server, "mcptest_lie"))
        assert picture.mime_type == "image/png"
        result = call(server, "mcptest_vector")
        assert not pictures(result) and "image/svg+xml is not a type the client displays" in texts(result)[0]
    finally:
        for spec in specs:
            REGISTRY.pop(spec.name, None)


# --------------------------------------------------------------------------- long-running without tasks


def test_a_long_running_tool_without_tasks_answers_at_once_with_the_job(server, engine):
    """The official client has no tasks extension: the call returns the queued job, then the job tools take over."""
    progress: list[tuple[float, float | None, str | None]] = []

    async def on_progress(value, total, message):
        progress.append((value, total, message))

    async def main():
        async with McpClient(server._mcp_server) as client:
            started = time.perf_counter()
            first = await client.call_tool("mcptest_sleep", {"seconds": 1.2, "steps": 6})
            took = time.perf_counter() - started
            job_id = first.structured_content["id"]
            # In process only FastMCP's client sends a progress token (the official one does over HTTP).
            async with Client(server) as fast:
                waited = await fast.call_tool_mcp("job_wait", {"job_id": job_id, "timeout": 20}, progress_handler=on_progress)
            looked = await client.call_tool("job_get", {"job_id": job_id, "with_events": True})
            listed = await client.call_tool("job_list", {"state": "succeeded"})
            return took, first, waited, looked, listed

    took, first, waited, looked, listed = run(main())
    assert took < 0.6, f"the call blocked for {took:.2f} s"  # the job itself takes 1.2 s
    assert first.is_error is False  # and the official client accepted it against the output schema
    job_id = first.structured_content["id"]
    assert first.structured_content["state"] in ("queued", "running") and first.structured_content["result"] is None
    assert first.structured_content["command"] == "mcptest.sleep"
    assert f"job_wait with job_id '{job_id}'" in texts(first)[0]
    assert engine.get_job(job_id).id == job_id  # it is the engine's job, not a copy

    assert waited.structured_content["state"] == "succeeded"
    assert waited.structured_content["result"] == {"slept": 1.2, "steps": 6}
    assert texts(waited)[0].startswith(f"job {job_id} (mcptest.sleep) succeeded in ")
    # progress notifications came from the job's events, with rising values
    values = [value for value, _, _ in progress]
    assert len(values) >= 2 and values == sorted(set(values)) and all(total == 1.0 for _, total, _ in progress)
    assert all(message and message.startswith("step ") for _, _, message in progress)

    kinds = [event["kind"] for event in looked.structured_content["events"]]
    assert kinds.count("progress") == 6 and kinds[0] == "state"
    assert [row["id"] for row in listed.structured_content["jobs"]] == [job_id]
    assert "result" not in listed.structured_content["jobs"][0]
    assert f"- {job_id}  mcptest.sleep  succeeded" in texts(listed)[0]


def test_job_wait_is_bounded_and_job_cancel_stops_the_job(server, engine):
    async def main():
        async with McpClient(server._mcp_server) as client:
            first = await client.call_tool("mcptest_sleep", {"seconds": 30, "steps": 300})
            job_id = first.structured_content["id"]
            started = time.perf_counter()
            still = await client.call_tool("job_wait", {"job_id": job_id, "timeout": 0.5})
            waited = time.perf_counter() - started
            cancelled = await client.call_tool("job_cancel", {"job_id": job_id})
            ended = await client.call_tool("job_wait", {"job_id": job_id, "timeout": 20})
            again = await client.call_tool("job_cancel", {"job_id": job_id})
            return waited, still, cancelled, ended, again

    waited, still, cancelled, ended, again = run(main())
    assert 0.4 < waited < 3.0
    assert still.is_error is False and still.structured_content["state"] == "running"
    assert texts(still)[0] == "Still running after waiting 0.5 s. Call job_wait again to keep waiting."
    assert texts(cancelled)[0].startswith("Cancel requested for job ")
    assert ended.structured_content["state"] == "cancelled" and "was cancelled" in texts(ended)[0]
    assert engine.get_job(ended.structured_content["id"]).state == "cancelled"
    assert texts(again)[0].startswith("Nothing to cancel")


def test_a_finished_job_shows_its_picture_and_a_failed_job_its_error(server):
    async def main():
        async with McpClient(server._mcp_server) as client:
            render = await client.call_tool("mcptest_render", {})
            shown = await client.call_tool("job_wait", {"job_id": render.structured_content["id"], "timeout": 20})
            failing = await client.call_tool("mcptest_sleep", {"seconds": 0.05, "steps": 1, "fail": True})
            failed = await client.call_tool("job_wait", {"job_id": failing.structured_content["id"], "timeout": 20})
            return shown, failed

    shown, failed = run(main())
    (picture,) = pictures(shown)
    assert picture.mime_type == "image/png" and support.png_size(base64.b64decode(picture.data)) == support.PNG_SIZE
    assert shown.structured_content["result"]["caption"] == "test view"
    # job_wait did its work, so this is not an error result; the text and the record say the job failed
    assert failed.is_error is False and failed.structured_content["state"] == "failed"
    assert failed.structured_content["error"]["code"] == "not_supported"
    assert "failed.\nnot_supported: this sleeper was told to fail\nhint: call it with fail=false" in texts(failed)[0]


def test_job_tools_report_an_unknown_job_and_bad_arguments_to_a_long_tool(server, engine):
    result = call(server, "job_get", {"job_id": "job_missing"})
    assert result.is_error is True
    assert texts(result) == ["not_found: no job with id 'job_missing'\nhint: job_list shows the jobs the engine knows"]
    result = call(server, "mcptest_sleep", {"seconds": "soon"})
    assert result.is_error is True and texts(result)[0].startswith("invalid_input: seconds: ")
    assert engine.list_jobs() == []  # nothing was queued
    empty = call(server, "job_list", {})
    assert empty.structured_content == {"jobs": []} and texts(empty)[0] == "job_list: no jobs."


def test_a_handshake_era_client_gets_the_same_tools_without_tasks(server):
    async def main():
        async with Client(server, mode="legacy") as client:
            tools = await client.list_tools()
            echo = await client.call_tool_mcp("mcptest_echo", {"text": "hi", "length": "1 in"})
            job = await client.call_tool_mcp("mcptest_sleep", {"seconds": 0.05, "steps": 1})
            return client.protocol_version, tools, echo, job

    version, tools, echo, job = run(main())
    assert version == "2025-11-25"
    assert len(tools) == len(support.SPECS) + 4
    assert all(tool.execution is None for tool in tools)  # no task support is advertised to old clients
    assert echo.structured_content["length_m"] == pytest.approx(0.0254)
    assert job.structured_content["state"] in ("queued", "running", "succeeded")


# --------------------------------------------------------------------------- fingerprints


def expected_fingerprints() -> dict[str, str]:
    """The same hash, computed here from the pydantic models alone."""
    http = pytest.importorskip("fea.interfaces.http")
    return {
        spec.name: http.schema_hash(
            spec.input_model.model_json_schema(mode="validation"),
            spec.output_model.model_json_schema(mode="serialization") if spec.output_model else None,
        )
        for spec in sorted(support.SPECS, key=lambda spec: spec.name)
    }


def test_fingerprints_equal_those_of_the_registry(server):
    http = pytest.importorskip("fea.interfaces.http")
    prints = imcp.tool_fingerprint(server)
    assert list(prints) == sorted(support.NAMES)
    assert prints == http.registry_fingerprint(support.NAMES)
    assert prints == expected_fingerprints()
    assert len(set(prints.values())) == len({(s.input_model, s.output_model) for s in support.SPECS})

    async def inside_a_loop():
        return imcp.tool_fingerprint(server), await imcp.tool_fingerprint_async(server)

    assert run(inside_a_loop()) == (prints, prints)


def test_a_changed_schema_changes_the_fingerprint(engine):
    from pydantic import BaseModel

    from fea.engine.registry import CommandSpec

    class EchoIn2(BaseModel):
        text: str
        length: float = 0.001  # no longer a quantity

    changed = CommandSpec("mcptest.echo", "Echo.", EchoIn2, support.EchoOut, lambda ctx, args: None)
    before = imcp.tool_fingerprint(imcp.create_mcp(engine, commands=support.SPECS))
    after = imcp.tool_fingerprint(imcp.create_mcp(engine, commands=[changed, *support.SPECS[1:]]))
    assert before["mcptest.echo"] != after["mcptest.echo"]
    assert {k: v for k, v in before.items() if k != "mcptest.echo"} == {k: v for k, v in after.items() if k != "mcptest.echo"}
