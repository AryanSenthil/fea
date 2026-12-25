"""study.mesh_series: run one study on several meshes of its part, coarse to fine, so that its error bands rest on a mesh series.

One result shows an estimate of its own mesh error; two or more on meshes that differ clearly show how far the numbers still
move. ``study.run`` compares a result with the stored results on coarser meshes by itself. This job makes those meshes and
those results: it plans the element sizes from the mesh settings of the study, checks before it starts that the elements stay
within a limit, makes every mesh before it solves anything, and then calls ``study.run`` once for each of them. It has no
solver, no mesher and no card of its own.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from fea.commands import _studyio as store
from fea.commands import study
from fea.commands._geometryio import clip, counted
from fea.commands._meshio import GMSH, MAX_NODES, estimate, length_text
from fea.commands.mesh import DEFAULT_TIMEOUT
from fea.core.errors import FeaError, InputError, JobCancelled, MeshError, NotSupportedError
from fea.core.study import MeshRecipe, StudySpec
from fea.core.units import Length
from fea.engine.registry import Context, command

log = logging.getLogger(__name__)

# ------------------------------------------------------------ named constants (the owner may change them)
#: Meshes in one series: with two the order of convergence is assumed, with three it is seen; each one more costs little beside the finest.
LEVELS_DEFAULT, LEVELS_MAX = 3, 5
#: Element size of a mesh over that of the next finer one. Below ``study.SERIES_SIZE_RATIO`` no band can be made.
RATIO_DEFAULT, RATIO_MAX = 1.5, 3.0
#: Elements of all the meshes together.
ELEMENTS_DEFAULT, ELEMENTS_MOST = 2_000_000, 20_000_000
#: Settings that would hold the coarse meshes at the size of the finest: the size of each level is worked out already.
WALL_KEYS = ("wall_thickness", "elements_through_thickness")
#: Parts of the progress of the job: the meshes, then the solves.
MESHED_AT = 0.25
#: Units of the quantities of the table.
UNITS = {"stress": "Pa", "displacement": "m", "frequency": "Hz", "buckling_factor": "", "temperature": "K"}


class SeriesArgs(study.StudyArgs):
    levels: int = Field(LEVELS_DEFAULT, ge=2, le=LEVELS_MAX, description=(
        "How many meshes. Three show how fast the numbers settle; two only assume it and give a wider band. Default 3."))
    ratio: float = Field(RATIO_DEFAULT, ge=study.SERIES_SIZE_RATIO, le=RATIO_MAX, description=(
        "Element size of each mesh over that of the next finer one. Default 1.5, which is about 3.4 times fewer elements."))
    finest_size: Length | None = Field(None, gt=0, description=(
        "Element size of the finest mesh, m or text such as '2 mm'. Default: the mesh settings of the study."))
    max_elements: int = Field(ELEMENTS_DEFAULT, ge=1, le=ELEMENTS_MOST, description=(
        "Refuse the series when all its meshes together have more elements than this. Default 2,000,000."))
    owner_accepts_failed_geometry: bool = Field(False, description=study.RunArgs.model_fields["owner_accepts_failed_geometry"].description)
    owner_accepts_mesh: bool = Field(False, description=study.RunArgs.model_fields["owner_accepts_mesh"].description)
    override_checks: list[str] = Field(default_factory=list, max_length=50, description=study.RunArgs.model_fields["override_checks"].description)
    note: str = Field("", max_length=500, description="Why this series, in a few words; kept with every result.")


class SeriesLevel(BaseModel):
    """One mesh of the series and what the study gave on it."""

    size: float = Field(description="Element size asked for, m.")
    mesh_id: str
    elements: int
    nodes: int
    mesh_reused: bool = Field(description="True: a stored mesh with the same settings was used.")
    result_id: str
    values: dict[str, float] = Field(description="The headline numbers a band is given for, SI units: stress Pa, displacement m, frequency Hz, temperature K.")


class SeriesOutput(BaseModel):
    result_id: str = Field(description="The result on the finest mesh. Its confidence card holds the bands of the series.")
    verdict: str = Field(description="What the meshes gave and how far the finest result can be trusted. Read it first.")
    study_id: str
    revision: int = Field(description="The revision of the study that was run.")
    levels: list[SeriesLevel] = Field(description="The meshes, coarsest first.")
    confidence: study.ConfidenceRow | None = Field(description="The confidence card of the finest result in short; results.confidence has it in full.")
    warnings: int = Field(description="Checks of the finest result that warn or fail.")
    warning_texts: list[str] = Field(description="The most important of them, failures first.")
    accepted: list[str] = Field(description="What ran only because the call accepted or overrode it. Say so with every number of this series.")
    notes: list[str]
    next: str


@dataclass(frozen=True)
class Plan:
    """A series whose study, part and sizes have nothing against them in the records."""

    stored: store.StoredStudy
    geometry: Any  # StoredGeometry
    recipes: list[MeshRecipe]  # coarsest first
    sizes: list[float]  # m
    elements: list[int]  # expected
    nodes: list[int]  # expected


def _coarser(recipe: MeshRecipe, resolved: Any, factor: float) -> MeshRecipe:
    """The recipe with every size, local ones too, larger by ``factor``: a mesh that is coarser everywhere, not only in the open."""
    around = resolved.elements_per_circle
    return MeshRecipe(
        fidelity="custom", size=resolved.size * factor, min_size=resolved.min_size * factor,
        elements_per_circle=0 if not around else max(3, round(around / factor)),
        refinements=[r.model_copy(update={"size": r.size * factor}) for r in recipe.refinements],
        point_sizes=[p.model_copy(update={"size": p.size * factor}) for p in recipe.point_sizes],
        curved=recipe.curved, conformal_interfaces=recipe.conformal_interfaces, deterministic=recipe.deterministic, threads=recipe.threads,
        extra={k: v for k, v in recipe.extra.items() if k not in WALL_KEYS})


def _refuse_foreign_temperatures(spec: StudySpec) -> None:
    named = [load.result_id for load in spec.loads if load.kind == "temperature_result"] + ([spec.temperature_from] if spec.temperature_from else [])
    if named:
        raise NotSupportedError(f"the study takes its temperatures from result '{named[0]}', which belongs to one mesh, so it cannot be run on a series of meshes",
                                code="mesh_series_needs_one_mesh", hint="put the heat conditions into this study (type 'thermal_stress'), or run study.run on each mesh by hand")


def _too_large(total: int, limit: int, sizes: Sequence[float], counts: Sequence[int], *, expected: bool) -> InputError:
    rows = ", ".join(f"{length_text(h)}: {n:,}" for h, n in zip(sizes, counts, strict=True))
    return InputError(f"the {len(sizes)} meshes {'are expected to have' if expected else 'have'} {total:,} elements together ({rows}), more than max_elements = {limit:,}",
                      code="mesh_series_too_large", hint="give a larger finest_size, fewer levels, or a higher max_elements; nothing was solved",
                      details={"elements": list(counts), "limit": limit, "sizes_m": list(sizes)})


def _plan(ws: Any, args: SeriesArgs) -> Plan:
    """The sizes of the series, or the refusal that the records alone can give; nothing heavy is loaded."""
    from fea.mesh.recipes import resolve_recipe

    stored = store.open_study(ws, args.study_id)
    spec = stored.spec
    geometry = store.geometry_of(ws, spec)
    store.settle_points(store.geometry_points(geometry), {store.ACCEPT_GEOMETRY: args.owner_accepts_failed_geometry})
    store.check_material_names(spec)
    _refuse_foreign_temperatures(spec)
    finest = spec.mesh if args.finest_size is None else spec.mesh.model_copy(update={"size": float(args.finest_size)})
    resolved = resolve_recipe(geometry.model, finest)
    factors = [args.ratio ** i for i in reversed(range(1, args.levels))]
    recipes = [*(_coarser(finest, resolved, f) for f in factors), finest]
    expected = [estimate(geometry.model, resolve_recipe(geometry.model, r), GMSH) for r in recipes]
    sizes = [*(resolved.size * f for f in factors), resolved.size]
    elements, nodes = [int(e.elements) for e in expected], [int(e.nodes) for e in expected]
    if sum(elements) > args.max_elements:
        raise _too_large(sum(elements), args.max_elements, sizes, elements, expected=True)
    if nodes[-1] > MAX_NODES:
        raise InputError(f"the finest mesh is expected to have {nodes[-1]:,} nodes, more than the {MAX_NODES:,} this platform solves", code="mesh_series_too_large",
                         hint="give a larger finest_size; nothing was solved", details={"expected_nodes": nodes[-1], "limit": MAX_NODES})
    return Plan(stored, geometry, recipes, sizes, elements, nodes)


def _series_needs_gpu(args: SeriesArgs) -> bool:
    """The lane of the job, and the first refusal, from the records (see ``study._run_needs_gpu``)."""
    store.check_study_id(args.study_id)
    found = store.find_anywhere(args.study_id)
    if found is None:
        return False
    ws, _ = found
    try:
        plan = _plan(ws, args)
        spec = plan.stored.spec
        if spec.solver.device == "cpu":
            return False
        backend = store.backend_of_run(ws, spec) if spec.solver.backend == "auto" else spec.solver.backend
        return store.gpu_plan(spec, plan.nodes[-1], plan.elements[-1], backend)[0] is not False
    except FeaError:
        raise
    except Exception as exc:  # noqa: BLE001 - a fault in the look-up must not keep a job out of the queue: the job makes the plan again
        log.warning("the mesh series of study %s could not be planned before it was queued: %s", args.study_id, exc)
        return True


class _Part:
    """The context of the job with its progress moved into one part of the whole."""

    def __init__(self, ctx: Context, start: float, end: float, what: str):
        self._ctx, self._start, self._width, self._what = ctx, start, end - start, what

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ctx, name)

    def progress(self, fraction: float | None, message: str = "") -> None:
        at = None if fraction is None else self._start + self._width * min(max(float(fraction), 0.0), 1.0)
        self._ctx.progress(at, f"{self._what}: {message}" if message else self._what)


def _make_meshes(ctx: Context, plan: Plan, args: SeriesArgs) -> list[tuple[Any, bool]]:
    """Every mesh of the series, stored, coarsest first: all of them before anything is solved."""
    from fea.commands import _meshmake as make
    from fea.mesh.recipes import resolve_recipe

    model, out = plan.geometry.model, []
    for i, (recipe, size) in enumerate(zip(plan.recipes, plan.sizes, strict=True)):
        ctx.check_cancelled()
        part = _Part(ctx, MESHED_AT * i / len(plan.sizes), MESHED_AT * (i + 1) / len(plan.sizes), f"mesh {i + 1} of {len(plan.sizes)}, {length_text(size)}")
        try:
            mesh, reused = make.run_gmsh(part, model, recipe, timeout=DEFAULT_TIMEOUT, reuse=True, end=0.93)
        except MeshError as exc:
            raise make.explain(exc, model, resolve_recipe(model, recipe), mesher=GMSH, timeout=DEFAULT_TIMEOUT, recipe=recipe) from exc
        stored = make.finish(part, mesh, plan.geometry, asked="gmsh", fallback=None, gate_accepted=not model.gate.passed)
        store.settle_points(store.mesh_points(ctx.workspace, stored, plan.stored.spec.geometry_id), {store.ACCEPT_MESH: args.owner_accepts_mesh})
        out.append((stored, reused))
    counts = [store.mesh_size(m)[1] for m, _ in out]
    if sum(counts) > args.max_elements:
        raise _too_large(sum(counts), args.max_elements, plan.sizes, counts, expected=False)
    apart = study.SERIES_SIZE_RATIO ** 3
    for (coarse, fine), (h, _) in zip(zip(counts, counts[1:], strict=False), zip(plan.sizes, plan.sizes[1:], strict=False), strict=True):
        if coarse * apart > fine:
            raise InputError(f"the mesh of {length_text(h)} has {coarse:,} elements and the next finer one {fine:,}: less than {apart:.1f} times as many, too few more for a "
                             "band from a mesh series", code="mesh_series_too_close", details={"elements": counts, "sizes_m": plan.sizes},
                             hint="the shape of the part sets the elements there, not the size: give a larger ratio or a smaller finest_size; nothing was solved")
    return out


def _verdict(levels: Sequence[SeriesLevel], last: study.RunOutput) -> str:
    rows = []
    for quantity, unit in UNITS.items():
        found = [level.values.get(quantity) for level in levels]
        if None not in found:
            rows.append(f"{quantity.replace('_', ' ')} {', '.join(f'{v:.5g}' for v in found)}{' ' + unit if unit else ''}")
    text = f"The study was solved on {len(levels)} meshes of {', '.join(f'{level.elements:,}' for level in levels)} elements"
    return clip(f"{text}{': ' + '; '.join(rows) if rows else ''}. On the finest: {last.verdict}", 1500)


@command("study.mesh_series", summary="Run a study on several meshes, coarse to fine, so that its error bands rest on how the numbers settle.",
         input=SeriesArgs, output=SeriesOutput, long_running=True, read_only=False, destructive=False, gpu_for=_series_needs_gpu, tags=("study",))
def mesh_series(ctx: Context, args: SeriesArgs) -> SeriesOutput:
    """A job with progress that can be cancelled. The finest mesh is the one the mesh settings of the study ask for (or finest_size);
    each coarser one has every size larger by 'ratio'. All meshes are made first, with Gmsh, and stored ones are used again. The series
    is refused before anything is solved when its meshes have more than max_elements together, or when two of them come out too alike for
    a band. The study then runs on each as study.run would, and every run stores a result of its own: a series that is cancelled or that
    fails on a finer mesh keeps the results it has. Read the card of the finest result: where the numbers do not settle, as at a sharp
    corner, it says so and gives no band."""
    ws = ctx.workspace
    ctx.progress(0.0, "planning the meshes")
    plan = _plan(ws, args)
    meshes = _make_meshes(ctx, plan, args)
    counts = [store.mesh_size(m)[1] for m, _ in meshes]
    levels: list[SeriesLevel] = []
    start, last = MESHED_AT, None
    for i, (mesh, reused) in enumerate(meshes):
        ctx.check_cancelled()
        end = MESHED_AT + (1.0 - MESHED_AT) * sum(counts[:i + 1]) / sum(counts)
        part = _Part(ctx, start, end, f"run {i + 1} of {len(meshes)}, {counts[i]:,} elements")
        try:
            last = study.run(part, study.RunArgs(study_id=args.study_id, mesh_id=mesh.id, owner_accepts_failed_geometry=args.owner_accepts_failed_geometry,
                                                 owner_accepts_mesh=args.owner_accepts_mesh, override_checks=args.override_checks, note=args.note))
        except JobCancelled:
            raise
        except FeaError as exc:
            exc.details = {**(exc.details or {}), "mesh_series": {"failed_on": mesh.id, "finished": [level.result_id for level in levels]}}
            if levels:
                exc.message = (f"The series stopped on mesh {i + 1} of {len(meshes)}: {exc.message.rstrip('. ')}. "
                               f"{counted(len(levels), 'result')} on coarser meshes {'is' if len(levels) == 1 else 'are'} stored: {', '.join(x.result_id for x in levels)}.")
            raise
        if last.revision != plan.stored.revision:
            raise InputError(f"the study was changed while its series ran (revision {plan.stored.revision}, now {last.revision}): the results are not of one study",
                             code="study_changed", hint="run the series again", details={"finished": [*(x.result_id for x in levels), last.result_id]})
        elements, nodes = counts[i], store.mesh_size(mesh)[0]
        levels.append(SeriesLevel(size=plan.sizes[i], mesh_id=mesh.id, elements=elements, nodes=nodes, mesh_reused=reused, result_id=last.result_id,
                                  values=_values(ws, last.result_id)))
        start = end
    ctx.progress(1.0, "done")
    return SeriesOutput(
        result_id=last.result_id, verdict=_verdict(levels, last), study_id=last.study_id, revision=last.revision, levels=levels, confidence=last.confidence,
        warnings=last.warnings, warning_texts=last.warning_texts, accepted=last.accepted, notes=last.notes,
        next=f"results.confidence result_id='{last.result_id}' has the bands with their method and the numbers of every mesh.")


def _values(ws: Any, result_id: str) -> dict[str, float]:
    """The headline numbers of a stored result that a band is given for."""
    from fea.results.store import load_result
    from fea.studies.evidence import headline_values

    return headline_values(load_result(ws, result_id, fields=[]))
