"""The test-part catalogue: build a part by name, write it as named STEP plus a JSON sidecar, report expected facts."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable, Mapping
from pathlib import Path

from fea.core.errors import GeometryError, InputError, NotFoundError

from . import _occ as o
from . import broken, parts_benchmark, parts_rounded, parts_structural
from .export import LENGTH_UNITS, write_step
from .model import (
    BodyFacts,
    BuiltPart,
    FaceFacts,
    Fault,
    FixtureFile,
    FixtureSpec,
    NamedFaceFacts,
    ParamValue,
)

log = logging.getLogger(__name__)

VOLUME_BUILD_RTOL = 1e-6  # a good part whose OCCT volume misses its closed form by more is a builder bug

_BAR = {"length": 100.0, "width": 10.0, "height": 10.0}


def _good(name, builder, defaults, description, thickness=None, moved=None) -> FixtureSpec:
    return FixtureSpec(name, "good", description, defaults, builder, thickness, moved)


def _broken(name, builder, defaults, description, codes, check, severity="fail") -> FixtureSpec:
    fault = Fault(codes=codes, severity=severity, description=description, check=check)
    return FixtureSpec(name, "broken", description, defaults, builder, fault=fault)


_SPECS: list[FixtureSpec] = [
    _good(
        "cantilever_bar",
        parts_structural.cantilever_bar,
        _BAR,
        "Rectangular bar along x; fixed at x=0, load at x=length.",
        "height",
    ),
    _good(
        "l_bracket",
        parts_structural.l_bracket,
        {
            "thickness": 5.0,
            "base_length": 60.0,
            "upright_height": 50.0,
            "width": 40.0,
            "fillet_radius": 5.0,
            "hole_diameter": 8.0,
            "hole_x": 35.0,
            "hole_spacing": 20.0,
            "n_holes": 2,
        },
        "L-bracket with an inside fillet and mounting holes hole_1, hole_2 through the base; load on the upright top.",
        "thickness",
        "hole_x",
    ),
    _good(
        "thin_wall_box",
        parts_structural.thin_wall_box,
        {"length": 80.0, "width": 60.0, "height": 40.0, "wall": 2.0, "floor": None},
        "Open-top enclosure; floor thickness follows wall unless given.",
        "wall",
    ),
    _good(
        "ribbed_plate",
        parts_structural.ribbed_plate,
        {
            "length": 200.0,
            "width": 100.0,
            "thickness": 5.0,
            "rib_count": 3,
            "rib_thickness": 4.0,
            "rib_height": 15.0,
        },
        "Plate with full-length stiffening ribs along x on its top face.",
        "thickness",
    ),
    _good(
        "plate_with_hole",
        parts_benchmark.plate_with_hole,
        {"length": 200.0, "width": 100.0, "thickness": 5.0, "hole_diameter": 20.0, "symmetry": "full"},
        "Plate with a central hole for the Kirsch concentration; symmetry 'full' or 'quarter'.",
        "thickness",
    ),
    _good(
        "thick_cylinder",
        parts_benchmark.thick_cylinder,
        {"inner_radius": 50.0, "outer_radius": 100.0, "length": 100.0, "symmetry": "full"},
        "Hollow cylinder along z for the Lame solution; symmetry 'full' or 'quarter'.",
        "outer_radius",
    ),
    _good(
        "stepped_shaft",
        parts_benchmark.stepped_shaft,
        {
            "large_diameter": 40.0,
            "small_diameter": 20.0,
            "large_length": 60.0,
            "small_length": 60.0,
            "fillet_radius": 3.0,
        },
        "Two-diameter shaft along z with a shoulder fillet; fixed at z=0.",
        "small_diameter",
    ),
    _good(
        "heat_sink",
        parts_benchmark.heat_sink,
        {
            "base_length": 100.0,
            "base_width": 80.0,
            "base_thickness": 6.0,
            "fin_count": 8,
            "fin_thickness": 2.0,
            "fin_height": 30.0,
        },
        "Base plate with parallel fins along x; heat enters base_bottom.",
        "fin_thickness",
    ),
    _good(
        "two_plate_assembly",
        parts_benchmark.two_plate_assembly,
        {"length": 100.0, "width": 50.0, "thickness_1": 5.0, "thickness_2": 5.0, "lap": 40.0, "gap": 0.0},
        "Two plates as two bodies in a lap joint, contact_1 on contact_2; gap > 0 opens a gap, < 0 overlaps.",
        "thickness_1",
    ),
    _good(
        "slender_column",
        parts_structural.slender_column,
        {"length": 1000.0, "width": 20.0, "depth": None},
        "Column along z for Euler buckling; square unless depth is given.",
        "width",
    ),
    _good(
        "ball_cut",
        parts_rounded.ball_cut,
        {"radius": 50.0, "cut": "pole_inside"},
        "Ball about the origin, whole or cut so that a pole lies inside a face, on an edge or in a corner.",
        "radius",
    ),
    _good(
        "domed_pin",
        parts_rounded.domed_pin,
        {"radius": 50.0, "length": 80.0},
        "Round pin along z with a half-ball end; fixed at the flat end.",
        "radius",
    ),
    _broken(
        "open_shell",
        broken.open_shell,
        _BAR,
        "The cantilever bar with its load face missing, written as a solid.",
        ["not_closed"],
        "free edges (edge used by one face) = 4; BRepCheck invalid",
    ),
    _broken(
        "two_bodies_unexpected",
        broken.two_bodies_unexpected,
        _BAR | {"slot": 0.5},
        "The cantilever bar cut clean through at mid-length: two bodies where one is expected.",
        ["body_count_mismatch"],
        "solids = 2, expected 1",
    ),
    _broken(
        "sliver_face",
        broken.sliver_face,
        _BAR | {"step": 1e-3},
        "The cantilever bar with half its top raised by 1 micrometre: a 0.001 mm strip face.",
        ["sliver_face"],
        "the face named 'sliver' has width 2*area/perimeter ~ step",
    ),
    _broken(
        "tiny_edge",
        broken.tiny_edge,
        _BAR | {"edge_length": 1e-6},
        "The cantilever bar with one edge split 1e-6 mm from its end.",
        ["tiny_edge"],
        "shortest edge length = edge_length; the solid stays valid",
    ),
    _broken(
        "self_intersecting",
        broken.self_intersecting,
        {"size": 30.0, "height": 10.0},
        "A prism on a bow-tie profile whose faces cross.",
        ["self_intersection", "invalid_shape"],
        "BRepCheck_Analyzer and BRepAlgoAPI_Check both invalid",
    ),
    _broken(
        "inch_units",
        broken.inch_units,
        _BAR,
        "A correct cantilever bar written in inches.",
        ["unit_not_mm"],
        "file length unit is INCH; SI size equals the mm bar",
        severity="warn",
    ),
    _broken(
        "wrong_scale",
        broken.wrong_scale,
        _BAR,
        "The cantilever bar modelled in metres but labelled millimetres: 1000x too small.",
        ["scale_suspect"],
        "bounding box 1000x smaller than the intended bar",
    ),
    _broken(
        "zero_thickness_wall",
        broken.zero_thickness_wall,
        {"length": 80.0, "width": 60.0, "height": 40.0, "wall": 2.0},
        "The thin-wall box with its x-max wall reduced to a sheet face of zero thickness.",
        ["loose_faces", "not_closed"],
        "one face outside any solid, with free edges",
    ),
    _broken(
        "non_manifold_edge",
        broken.non_manifold_edge,
        {"size": 10.0},
        "Two cubes sharing one edge in a single solid.",
        ["non_manifold_edge"],
        "one edge used by four faces",
    ),
]
_CATALOG: dict[str, FixtureSpec] = {s.name: s for s in _SPECS}


def catalog() -> dict[str, FixtureSpec]:
    """Every test part by name, good and broken."""
    return dict(_CATALOG)


def _spec(name: str) -> FixtureSpec:
    if name not in _CATALOG:
        raise NotFoundError(f"no test part named '{name}'", hint=f"known parts: {sorted(_CATALOG)}")
    return _CATALOG[name]


def _resolve_params(spec: FixtureSpec, params: Mapping[str, ParamValue]) -> dict[str, ParamValue]:
    unknown = set(params) - set(spec.defaults)
    if unknown:
        raise InputError(
            f"{spec.name} has no parameter(s) {sorted(unknown)}", hint=f"use {sorted(spec.defaults)}"
        )
    out = dict(spec.defaults)
    for key, value in params.items():
        default = spec.defaults[key]
        if isinstance(value, bool) or (value is not None and not isinstance(value, (int, float, str))):
            raise InputError(f"{spec.name}.{key} must be a number or text, got {value!r}")
        if isinstance(default, int) and not isinstance(default, bool) and not isinstance(value, int):
            if not (isinstance(value, float) and value.is_integer()):
                raise InputError(f"{spec.name}.{key} must be a whole number, got {value!r}")
            value = int(value)
        if isinstance(default, float) and isinstance(value, int):
            value = float(value)
        if isinstance(value, float) and not math.isfinite(value):
            raise InputError(f"{spec.name}.{key} must be finite, got {value!r}")
        out[key] = value
    return out


def _fmt(value: ParamValue) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def file_stem(name: str, params: Mapping[str, ParamValue]) -> str:
    """File name (no suffix) for a part: its name, plus the parameters that differ from the defaults."""
    defaults = _spec(name).defaults
    changed = [f"{k}-{_fmt(v)}" for k, v in sorted(params.items()) if v != defaults[k]]
    return "__".join([name, *changed])


def _scaled(v: tuple[float, ...], s: float) -> tuple:
    return tuple(x * s for x in v)


def _facts(built: BuiltPart, scale: float) -> dict:
    named: dict[str, NamedFaceFacts] = {}
    for fname, flist in built.face_names.items():
        items = []
        for f in flist:
            area, c = o.area_and_centroid(f)
            items.append(
                FaceFacts(area=area * scale**2, centroid=_scaled(c, scale), surface_type=o.surface_type(f))
            )
        total = sum(i.area for i in items)
        cen = (
            tuple(sum(i.area * i.centroid[k] for i in items) / total for k in range(3))
            if total
            else (0.0,) * 3
        )
        named[fname] = NamedFaceFacts(count=len(items), area=total, centroid=cen, faces=items)
    bodies = {}
    for bname, blist in built.body_names.items():
        if len(blist) == 1 and o.solids(blist[0]):
            body = blist[0]
            bodies[bname] = BodyFacts(
                volume=o.volume(body) * scale**3,
                centroid=_scaled(o.volume_centroid(body), scale),
                face_count=len(o.faces(body)),
            )
    return {
        "volume": o.volume(built.shape) * scale**3,
        "volume_exact": None if built.volume_exact is None else built.volume_exact * scale**3,
        "volume_note": built.volume_note,
        "body_count": len(o.solids(built.shape)),
        "face_count": len(o.faces(built.shape)),
        "bbox": _scaled(o.bbox(built.shape), scale),
        "named_faces": named,
        "bodies": bodies,
    }


def _check_good(spec: FixtureSpec, built: BuiltPart, facts: dict) -> None:
    if not o.is_valid(built.shape):
        raise GeometryError(f"{spec.name}: the built part is not a valid solid", code="fixture_build_failed")
    for fname, flist in built.face_names.items():
        if not flist:
            raise GeometryError(
                f"{spec.name}: face name '{fname}' matched no face", code="fixture_build_failed"
            )
    exact = facts["volume_exact"]
    if exact is not None and abs(facts["volume"] - exact) > VOLUME_BUILD_RTOL * abs(exact):
        raise GeometryError(
            f"{spec.name}: volume {facts['volume']} m^3 differs from closed form {exact} m^3",
            code="fixture_build_failed",
        )


def build(name: str, out_dir: str | Path, **params: ParamValue) -> FixtureFile:
    """Build one catalogue part, write ``<stem>.step`` and ``<stem>.json`` into ``out_dir``, return the facts."""
    spec = _spec(name)
    values = _resolve_params(spec, params)
    built = spec.builder(**values)
    built.face_names = {k: v for k, v in built.face_names.items() if v}  # broken parts may lose a face
    scale = LENGTH_UNITS[built.unit][1]
    facts = _facts(built, scale)
    if spec.kind == "good":
        _check_good(spec, built, facts)
    out_dir = Path(out_dir)
    stem = file_stem(name, values)
    step = write_step(
        built.shape,
        out_dir / f"{stem}.step",
        face_names=built.face_names,
        body_names=built.body_names,
        unit=built.unit,
    )
    sidecar = out_dir / f"{stem}.json"
    fixture = FixtureFile(
        name=name,
        kind=spec.kind,
        step_path=step,
        sidecar_path=sidecar.resolve(),
        params=values,
        length_unit=built.unit,
        unit_scale_to_m=scale,
        face_names=list(built.face_names),
        body_names=list(built.body_names),
        fault=spec.fault,
        fault_measured=built.fault_measured,
        **facts,
    )
    data = fixture.model_dump(mode="json")
    data["step_path"], data["sidecar_path"] = step.name, sidecar.name  # keep the sidecar location-independent
    sidecar.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    log.debug("built %s -> %s", name, step)
    return fixture


def variants(
    name: str, param: str, values: Iterable[ParamValue], out_dir: str | Path, **params: ParamValue
) -> list[FixtureFile]:
    """Write one STEP per value of ``param`` (other parameters from ``params`` or the defaults)."""
    if param not in _spec(name).defaults:
        raise InputError(f"{name} has no parameter '{param}'")
    return [build(name, out_dir, **(params | {param: v})) for v in values]
