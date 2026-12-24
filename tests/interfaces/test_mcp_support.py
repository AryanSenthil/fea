"""Test-only commands and helpers for the MCP interface tests (no tests in this file).

The commands are built as ``CommandSpec`` objects and put into the registry only while a test
runs (``engine_for``), so they never show up in another builder's tests.
"""

from __future__ import annotations

import asyncio
import contextlib
import random
import socket
import struct
import threading
import time
import zlib
from collections.abc import Coroutine, Iterator
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from fea.core.errors import InputError, NotSupportedError
from fea.core.units import Length
from fea.core.workspace import Workspace
from fea.engine.local import LocalEngine
from fea.engine.registry import REGISTRY, CommandSpec, ImageOutput

PNG_SIZE = (8, 6)


def run(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run one async test body."""
    return asyncio.run(coro)


def make_png(path: Path, width: int, height: int, rgb: tuple[int, int, int] = (200, 30, 30)) -> bytes:
    """Write a small valid PNG (8-bit RGB) and return its bytes."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    rows = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)
    return png


def noise_png(path: Path, size: int, seed: int = 0) -> bytes:
    """Write a valid PNG of close to ``size`` bytes that cannot be made smaller (coloured noise, stored as it is)."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    width, noise = 256, random.Random(seed)
    height = max(1, size // (3 * width + 1))
    rows = b"".join(b"\x00" + noise.randbytes(3 * width) for _ in range(height))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows, 0))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)
    return png


def png_size(data: bytes) -> tuple[int, int]:
    """Width and height from a PNG's header."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
    return struct.unpack(">II", data[16:24])


# --------------------------------------------------------------------------- commands


class EchoIn(BaseModel):
    text: str = Field(description="What to say back.")
    length: Length = 0.001
    repeat: int = Field(default=1, ge=1, le=5, description="How many times to repeat the text.")


class EchoOut(BaseModel):
    text: str
    length_m: float
    words: list[str] = Field(default_factory=list)


def _echo(ctx, args: EchoIn) -> EchoOut:
    """Says the text back and reports the length in metres. Use it to check the connection."""
    return EchoOut(text=" ".join([args.text] * args.repeat), length_m=args.length, words=args.text.split())


class SleepIn(BaseModel):
    seconds: float = Field(default=0.6, ge=0, description="How long to sleep in total, in seconds.")
    steps: int = Field(default=6, ge=1)
    fail: bool = False


class SleepOut(BaseModel):
    slept: float
    steps: int


def _sleep(ctx, args: SleepIn) -> SleepOut:
    for i in range(args.steps):
        ctx.check_cancelled()
        ctx.progress(i / args.steps, f"step {i + 1} of {args.steps}")
        time.sleep(args.seconds / args.steps)
    ctx.check_cancelled()
    if args.fail:
        raise NotSupportedError("this sleeper was told to fail", hint="call it with fail=false")
    return SleepOut(slept=args.seconds, steps=args.steps)


class FailIn(BaseModel):
    kind: Literal["input", "unsupported", "crash", "bad_output"] = "input"


def _fail(ctx, args: FailIn) -> Any:
    if args.kind == "input":
        raise InputError("the widget 'w9' does not exist", hint="list the widgets first", details={"known": ["w1", "w2"]})
    if args.kind == "unsupported":
        raise NotSupportedError("shells are not built yet")
    raise RuntimeError("boom")


def _bad_output(ctx, args: FailIn) -> Any:
    return {"text": "x"}  # does not fit EchoOut: length_m is missing


class ImageIn(BaseModel):
    where: Literal["workspace", "relative", "outside", "missing"] = "workspace"


def _image_path(ctx, where: str) -> str:
    root = Path(ctx.workspace.root)
    if where == "outside":
        path = root.parent / "outside.png"
    elif where == "missing":
        return str(root / "renders" / "nothing.png")
    else:
        path = root / "renders" / "view.png"
    make_png(path, *PNG_SIZE)
    return "renders/view.png" if where == "relative" else str(path)


def _image(ctx, args: ImageIn) -> ImageOutput:
    return ImageOutput(path=_image_path(ctx, args.where), width=PNG_SIZE[0], height=PNG_SIZE[1], caption="test view")


class ReportOut(BaseModel):
    title: str
    picture: ImageOutput
    extras: list[ImageOutput] = Field(default_factory=list)


def _report(ctx, args: ImageIn) -> ReportOut:
    shot = ImageOutput(path=_image_path(ctx, args.where), width=PNG_SIZE[0], height=PNG_SIZE[1], caption="front")
    return ReportOut(title="two views", picture=shot, extras=[shot.model_copy(update={"caption": "side"})])


def _render(ctx, args: ImageIn) -> ImageOutput:
    ctx.progress(0.5, "drawing")
    return _image(ctx, args)


class EmptyIn(BaseModel):
    pass


def _noout(ctx, args: EmptyIn) -> Any:
    return {"note": "no output model", "ratio": float("nan")}


class GalleryIn(BaseModel):
    sizes: list[int] = Field(default_factory=lambda: [300_000] * 5, description="Bytes of each picture.")
    pause: float = Field(default=0.0, ge=0, description="Seconds between two pictures, with a progress report each time.")


class GalleryOut(BaseModel):
    pictures: list[ImageOutput] = Field(default_factory=list)


def _gallery(ctx, args: GalleryIn) -> GalleryOut:
    """Several pictures of a given size, like the animated modes of a modal result."""
    folder = Path(ctx.workspace.root) / "renders"
    shots = []
    for i, size in enumerate(args.sizes):
        ctx.check_cancelled()
        ctx.progress(i / len(args.sizes), f"picture {i + 1} of {len(args.sizes)}")
        time.sleep(args.pause)
        noise_png(folder / f"mode{i + 1}.png", size, seed=i)
        shots.append(ImageOutput(path=str(folder / f"mode{i + 1}.png"), caption=f"mode {i + 1}"))
    return GalleryOut(pictures=shots)


#: Not among ``SPECS``: a test that needs them registers them itself (``gallery_registered``).
GALLERY: tuple[CommandSpec, ...] = (
    CommandSpec("mcptest.gallery", "Return several pictures of given sizes (test command).", GalleryIn, GalleryOut, _gallery),
    CommandSpec("mcptest.gallery_job", "Draw several pictures of given sizes as a job (test command).", GalleryIn, GalleryOut, _gallery, long_running=True),
)


@contextlib.contextmanager
def gallery_registered() -> Iterator[tuple[CommandSpec, ...]]:
    """Put the gallery commands into the registry for the duration of a test."""
    for spec in GALLERY:
        REGISTRY[spec.name] = spec
    try:
        yield GALLERY
    finally:
        for spec in GALLERY:
            REGISTRY.pop(spec.name, None)


SPECS: tuple[CommandSpec, ...] = (
    CommandSpec("mcptest.echo", "Echo the text back (test command).", EchoIn, EchoOut, _echo, description=_echo.__doc__ or ""),
    CommandSpec("mcptest.sleep", "Sleep in steps, reporting progress (test command).", SleepIn, SleepOut, _sleep,
                long_running=True, read_only=False, tags=("test",)),
    CommandSpec("mcptest.fail", "Raise an error on purpose (test command).", FailIn, None, _fail),
    CommandSpec("mcptest.bad_output", "Return output that does not fit its model (test command).", FailIn, EchoOut, _bad_output),
    CommandSpec("mcptest.image", "Write a small PNG and return it (test command).", ImageIn, ImageOutput, _image),
    CommandSpec("mcptest.report", "Return a report with pictures inside (test command).", ImageIn, ReportOut, _report),
    CommandSpec("mcptest.render", "Draw a picture as a job (test command).", ImageIn, ImageOutput, _render, long_running=True, gpu=True),
    CommandSpec("mcptest.noout", "Return a plain dictionary (test command).", EmptyIn, None, _noout),
)
NAMES = tuple(spec.name for spec in SPECS)
JOB_TOOLS = ("job_get", "job_list", "job_cancel", "job_wait")


@contextlib.contextmanager
def registered() -> Iterator[None]:
    """Put the test commands into the registry for the duration of a test."""
    for spec in SPECS:
        REGISTRY[spec.name] = spec
    try:
        yield
    finally:
        for spec in SPECS:
            REGISTRY.pop(spec.name, None)


@contextlib.contextmanager
def engine_for(workspace: Workspace) -> Iterator[LocalEngine]:
    """A ``LocalEngine`` over ``workspace`` with the test commands registered."""
    with registered():
        engine = LocalEngine(workspace, max_workers=4)
        try:
            yield engine
        finally:
            engine.close()


# --------------------------------------------------------------------------- a real HTTP server


@contextlib.contextmanager
def serving(app: Any) -> Iterator[str]:
    """Serve an ASGI app with uvicorn on an ephemeral loopback port in a thread; yields its base URL."""
    import uvicorn

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="on"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, name="mcp-test-http", daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("the test HTTP server did not start")
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=20)
        sock.close()
