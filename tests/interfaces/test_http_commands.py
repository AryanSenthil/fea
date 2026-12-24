"""Test-only commands for the HTTP interface tests, and fixtures that register them only while needed.

Other ``test_http*`` / ``test_server*`` modules import the fixtures from here. The commands are removed
from the registry when the module that used them finishes, so other builders' tests never see them.
"""

import base64
import time
from enum import StrEnum
from typing import Annotated, Literal

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field

from fea.core.errors import InputError
from fea.core.units import ForceVector, Length, Pressure
from fea.engine.local import LocalEngine
from fea.engine.registry import REGISTRY, ImageOutput, command
from fea.interfaces.http import create_app

TOKEN = "t" * 20 + "-test-token-for-http-interface-0123"  # 54 characters, test value only
PORT = 47999
BASE_URL = f"http://127.0.0.1:{PORT}"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
#: A valid 1x1 PNG.
PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


class EchoIn(BaseModel):
    length: Length = Field(description="a length to echo back in metres")
    label: str = ""
    force: ForceVector | None = None


class EchoOut(BaseModel):
    length_m: float
    label: str
    force_n: list[float] | None = None


class SleepIn(BaseModel):
    seconds: float = Field(0.5, ge=0, le=30)
    steps: int = Field(5, ge=1, le=100)


class SleepOut(BaseModel):
    slept: float
    steps_done: int


class Nothing(BaseModel):
    pass


class StatusOut(BaseModel):
    ok: bool = True
    note: str = "fine"


class RenderOut(BaseModel):
    image: ImageOutput
    relative: str


class Kind(StrEnum):
    steel = "steel"
    aluminium = "aluminium"


class PressureLoad(BaseModel):
    type: Literal["pressure"] = "pressure"
    faces: list[int] = Field(min_length=1)
    value: Pressure


class ForceLoad(BaseModel):
    type: Literal["force"] = "force"
    faces: list[int]
    vector: ForceVector


class RichIn(BaseModel):
    """Many schema features at once.\fText after a form feed is hidden by FastAPI."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=40, pattern=r"^[a-z_]+$")
    kind: Kind = Kind.steel
    mode: Literal["quick", "accurate"] = "quick"
    loads: list[Annotated[PressureLoad | ForceLoad, Field(discriminator="type")]] = []
    weights: dict[str, float] = {}
    thickness: Length | None = None
    tolerance: float = Field(1e-6, gt=0, le=1.0)
    count: int = Field(3, ge=1, multiple_of=1)


class RichOut(BaseModel):
    summary: str
    per_load: list[float] = []
    nested: RichIn | None = None


def rich(ctx, args: RichIn) -> RichOut:
    return RichOut(summary=f"{args.name}:{len(args.loads)}", per_load=[1.0] * len(args.loads), nested=args)


def echo(ctx, args: EchoIn) -> EchoOut:
    return EchoOut(length_m=args.length, label=args.label, force_n=list(args.force) if args.force else None)


def sleeper(ctx, args: SleepIn) -> SleepOut:
    for i in range(args.steps):
        ctx.check_cancelled()
        ctx.progress((i + 1) / args.steps, f"step {i + 1} of {args.steps}")
        time.sleep(args.seconds / args.steps)
    return SleepOut(slept=args.seconds, steps_done=args.steps)


def fail(ctx, args: Nothing) -> StatusOut:
    raise InputError("the widget is too small", hint="make it at least 2 mm")


def crash(ctx, args: Nothing) -> StatusOut:
    raise RuntimeError("secret internal detail C:\\Users\\someone\\private")


def status(ctx, args: Nothing) -> StatusOut:
    return StatusOut()


def render(ctx, args: Nothing) -> RenderOut:
    folder = ctx.workspace.result_dir("res_test") / "renders"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "view.png"
    path.write_bytes(PNG_1X1)
    return RenderOut(image=ImageOutput(path=str(path), width=1, height=1, caption="a test picture"),
                     relative="results/res_test/renders/view.png")


SPECS = [
    dict(name="testhttp.echo", summary="Echo a length", input=EchoIn, output=EchoOut, fn=echo),
    dict(name="testhttp.sleep", summary="Sleep with progress", input=SleepIn, output=SleepOut, fn=sleeper, long_running=True),
    dict(name="testhttp.fail", summary="Raise an input error", input=Nothing, output=StatusOut, fn=fail),
    dict(name="testhttp.crash", summary="Raise an unexpected error", input=Nothing, output=StatusOut, fn=crash),
    dict(name="testhttp.status", summary="No input at all", input=Nothing, output=StatusOut, fn=status),
    dict(name="testhttp.render", summary="Return a picture", input=Nothing, output=RenderOut, fn=render),
    dict(name="testhttp.nooutput", summary="Long job with no output model", input=SleepIn, output=None, fn=sleeper,
         long_running=True),
    dict(name="testhttp.rich", summary="Many schema features", input=RichIn, output=RichOut, fn=rich, read_only=False,
         tags=("test",)),
]


def register_test_commands() -> list[str]:
    for spec in SPECS:
        options = {k: v for k, v in spec.items() if k not in ("name", "fn")}
        command(spec["name"], **options)(spec["fn"])
    return [s["name"] for s in SPECS]


def unregister_test_commands() -> None:
    for spec in SPECS:
        REGISTRY.pop(spec["name"], None)


@pytest.fixture(scope="module")
def http_commands():
    names = register_test_commands()
    yield names
    unregister_test_commands()


@pytest.fixture(scope="module")
def engine(http_commands, tmp_path_factory):
    from fea.core.workspace import Workspace

    eng = LocalEngine(Workspace(tmp_path_factory.mktemp("http") / "ws"), max_workers=4)
    yield eng
    eng.close()


@pytest.fixture(scope="module")
def app(engine):
    return create_app(engine, token=TOKEN)


@pytest.fixture(scope="module")
def client(app):
    with TestClient(app, base_url=BASE_URL, raise_server_exceptions=False) as c:
        c.headers.update(AUTH)
        yield c


def test_registration_is_temporary(http_commands):
    assert set(http_commands) <= set(REGISTRY)


def test_commands_run_in_process(engine):
    out = engine.call("testhttp.echo", {"length": "2 mm"})
    assert out.length_m == pytest.approx(0.002, rel=1e-12)
