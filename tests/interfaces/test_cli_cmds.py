"""Test-only commands for the CLI and client tests. Importing this module registers them; it has no tests.

Subprocess tests load it with ``FEA_EXTRA_COMMAND_MODULES=test_cli_cmds`` and this folder on ``PYTHONPATH``.
"""

import struct
import time
import zlib
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from fea.core.errors import InputError, NotSupportedError
from fea.core.results import Check, ConfidenceCard
from fea.core.units import Length
from fea.engine.registry import ImageOutput, command


class Finish(StrEnum):
    ROUGH = "rough"
    FINE = "fine"


class Nested(BaseModel):
    a: int = 1
    tags: list[str] = Field(default_factory=list)


class EchoIn(BaseModel):
    label: str = Field(description="Text to echo back.")
    size: Length = Field(description="A length: a number in m, or text with units such as '2 mm'.")
    count: int = Field(3, description="A whole number.")
    scale: float = Field(1.0, description="A plain number.")
    finish: Finish | None = Field(None, description="An optional choice.")
    flag: bool = Field(False, description="A switch.")
    nested: Nested = Field(default_factory=Nested, description="A nested model.")
    points: list[float] = Field(default_factory=list, description="A list of numbers.")


class EchoOut(BaseModel):
    label: str
    size_m: float
    count: int
    scale: float
    finish: Finish | None
    flag: bool
    nested: Nested
    points: list[float]


@command("clitest.echo", summary="Echo the input back (test command).", input=EchoIn, output=EchoOut,
         description="Returns its input, with the length converted to metres.")
def echo(ctx, args: EchoIn) -> EchoOut:
    return EchoOut(label=args.label, size_m=args.size, count=args.count, scale=args.scale, finish=args.finish,
                   flag=args.flag, nested=args.nested, points=args.points)


class SleepIn(BaseModel):
    seconds: float = Field(0.5, description="Total time to sleep, in seconds.")
    steps: int = Field(5, description="Progress reports.")
    fail: bool = Field(False, description="Fail with not_supported at the end.")


class SleepOut(BaseModel):
    slept: float
    steps: int


@command("clitest.sleep", summary="Sleep while reporting progress (test command).", input=SleepIn, output=SleepOut,
         long_running=True)
def sleep(ctx, args: SleepIn) -> SleepOut:
    for i in range(args.steps):
        ctx.check_cancelled()
        ctx.progress((i + 1) / args.steps, f"step {i + 1} of {args.steps}")
        time.sleep(args.seconds / args.steps)
    ctx.check_cancelled()
    if args.fail:
        raise NotSupportedError("the sleeper was asked to fail", hint="call it with fail=false")
    return SleepOut(slept=args.seconds, steps=args.steps)


class FailIn(BaseModel):
    kind: Literal["input", "not_supported", "crash"] = Field("input", description="Which error to raise.")


@command("clitest.fail", summary="Raise an error on purpose (test command).", input=FailIn)
def fail(ctx, args: FailIn) -> None:
    if args.kind == "input":
        raise InputError("the thing was wrong", hint="give the right thing", details={"field": "thing"})
    if args.kind == "not_supported":
        raise NotSupportedError("this build cannot do that yet")
    raise RuntimeError("an unexpected crash")


class ImageIn(BaseModel):
    name: str = Field("view", description="File name without extension.")


def _png_1x1() -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00")) + chunk(b"IEND", b"")


@command("clitest.image", summary="Write a 1x1 PNG and return it (test command).", input=ImageIn, output=ImageOutput)
def image(ctx, args: ImageIn) -> ImageOutput:
    path = ctx.workspace.root / "results" / f"{args.name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_png_1x1())
    return ImageOutput(path=str(path), width=1, height=1, caption="a test view")


class EmptyIn(BaseModel):
    pass


class PingOut(BaseModel):
    pong: bool = True


@command("clitest.deep.make_thing", summary="A three-level name with an underscore (test command).", input=EmptyIn, output=PingOut)
def make_thing(ctx, args: EmptyIn) -> PingOut:
    return PingOut()


class ReportOut(BaseModel):
    title: str
    lines: list[str]

    def text(self) -> str:
        return f"REPORT {self.title}\n" + "\n".join(f"* {line}" for line in self.lines)


@command("clitest.report", summary="A job whose output renders itself as text (test command).", input=EmptyIn, output=ReportOut,
         long_running=True)
def report(ctx, args: EmptyIn) -> ReportOut:
    return ReportOut(title="demo", lines=["one", "two"])


def make_card() -> ConfidenceCard:
    return ConfidenceCard(status="warn", fidelity="standard", error_band={"stress": None},
                          checks=[Check(name="equilibrium", status="pass", message="Reactions balance the loads.")])


@command("clitest.card", summary="Return a confidence card (test command).", input=EmptyIn, output=ConfidenceCard)
def card(ctx, args: EmptyIn) -> ConfidenceCard:
    return make_card()
