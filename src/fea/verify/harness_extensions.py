"""Apply a benchmark case's ``extensions`` around a run: edge supports, a temperature field, an end moment.

A case carries an extension for what its study does not say: a temperature field that is not linear in the coordinates
(``nafems_le11``), or an edge support or moment kept out of the study (no case today: ``fea.core.study.EdgeDisplacement``
and ``MomentLoad`` say both). The harness applies it itself and then checks in the result that it took effect. A run whose extension cannot be applied
or cannot be confirmed is refused with ``NotRun``; a case is never solved without its extensions.

How each one is applied (each is stated in the report next to the numbers):

* In-house, edge support: the mesh is handed to ``fea.studies.run.run_study`` as a ``Mesh`` subclass that
  answers one extra face id with the nodes of the edge, and the study gets a ``Displacement`` support on
  that id. The whole in-house runner is used unchanged.
* In-house, temperature field: ``run_study(..., temperature=<nodal K>)``, the runner's own argument.
* In-house, moment: refused. The in-house solvers have no rigid coupling.
* CalculiX, all three: the harness writes the deck with the public writers (``fea.ccx.steps_linear``,
  ``fea.ccx.steps_nonlinear``, ``fea.ccx.model.write_deck``), adds the cards of the extension, runs
  ``fea.ccx.runner.run_ccx`` and reads the ``.frd`` file (about six digits). This path does not go through
  ``fea.ccx.solve.run_ccx_study``, so its results carry no reaction totals from the ``.dat`` file.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from fea.core.geometry import FacesById
from fea.core.mesh import Mesh
from fea.core.results import Check, Provenance, ResultSet
from fea.core.study import Displacement, StudySpec, StudyType
from fea.verify.cases.base import BenchmarkCase, EdgeSupport, MomentLoad, TemperatureField

log = logging.getLogger(__name__)

#: A prescribed displacement counts as honoured when the result is within this fraction of the largest
#: displacement of the step (in-house, double precision).
EDGE_TOLERANCE_INHOUSE = 1e-9
#: The same for results read from a CalculiX ``.frd`` file, which carries about six digits.
EDGE_TOLERANCE_FRD = 1e-5
#: The temperature a result reports must match the prescribed field within this many kelvin.
TEMPERATURE_TOLERANCE_K = 1e-3
#: The moment the root support returns must match the applied one within this fraction.
MOMENT_TOLERANCE = 1e-3
#: Fewest nodes an edge between two faces must have (two corners and a mid-side node).
MIN_EDGE_NODES = 3
#: CalculiX node-set name of the k-th edge support the harness adds.
EDGE_SET_PREFIX = "HXEDGE"
#: Entries per data line of a node set (a line holds at most 16).
SET_ENTRIES_PER_LINE = 12
#: Cards that end the load part of a step: harness cards are put before the first of them.
OUTPUT_CARDS = ("*NODE FILE", "*EL FILE", "*NODE PRINT", "*EL PRINT", "*CONTACT FILE", "*END STEP")
#: Name of the ``*TIME POINTS`` list the harness adds so that results are written at the load factors targets ask for.
TIME_POINTS_NAME = "HXTP"
#: Entries per data line of a ``*TIME POINTS`` card (CalculiX reads at most 8).
TIME_POINTS_PER_LINE = 6
#: Evenly spaced result frames of a harness-written nonlinear run, besides the load factors targets read.
EVEN_OUTPUT_FRAMES = 10


class NotRun(Exception):
    """The harness will not, or cannot, run this: ``reason`` goes into the report as it is."""

    def __init__(self, reason: str, code: str = "not_run"):
        super().__init__(reason)
        self.reason = reason
        self.code = code


@dataclass
class Applied:
    """A study made ready for a runner, and the check that its extensions took effect."""

    mesh: Mesh
    study: StudySpec
    run_kwargs: dict[str, Any] = field(default_factory=dict)
    how: list[str] = field(default_factory=list)  # one plain sentence per extension
    checks: list[Callable[[ResultSet], str | None]] = field(default_factory=list)  # each returns a problem or None

    def problems(self, result: ResultSet) -> list[str]:
        return [p for p in (check(result) for check in self.checks) if p]


# ------------------------------------------------------------------------------------ edge support
@dataclass(eq=False)
class EdgeFaceMesh(Mesh):
    """A mesh that also answers extra face ids, each standing for the nodes of one edge.

    The arrays are the original mesh's. ``face_nodes`` returns the edge's nodes for an extra id; the extra ids
    have no triangles, so loads cannot be put on them.
    """

    edge_faces: dict[int, np.ndarray] = field(default_factory=dict)

    def _split(self, face_ids) -> tuple[list[int], list[int]]:
        ids = [int(i) for i in np.atleast_1d(np.asarray(face_ids))]
        return [i for i in ids if i not in self.edge_faces], [i for i in ids if i in self.edge_faces]

    def face_tris(self, face_ids) -> np.ndarray:
        real, _ = self._split(face_ids)
        return super().face_tris(real) if real else np.zeros(0, dtype=np.int64)

    def face_nodes(self, face_ids) -> np.ndarray:
        real, extra = self._split(face_ids)
        parts = [self.edge_faces[i] for i in extra]
        if real:
            parts.append(super().face_nodes(real))
        return np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)


def edge_nodes(mesh: Mesh, faces_a: Sequence[int], faces_b: Sequence[int]) -> np.ndarray:
    """Mesh nodes common to two face sets: the nodes of their shared edge(s)."""
    return np.intersect1d(mesh.face_nodes(list(faces_a)), mesh.face_nodes(list(faces_b)))


def _edge_sets(case: BenchmarkCase, mesh: Mesh, face_ids: Callable[[Sequence[str]], list[int]]
               ) -> list[tuple[EdgeSupport, np.ndarray]]:
    out = []
    for ext in case.extensions:
        if not isinstance(ext, EdgeSupport):
            continue
        nodes = edge_nodes(mesh, face_ids([ext.between[0]]), face_ids([ext.between[1]]))
        if nodes.size < MIN_EDGE_NODES:
            raise NotRun(f"the faces '{ext.between[0]}' and '{ext.between[1]}' share {nodes.size} mesh node(s): "
                         "no edge to support", code="extension_edge_missing")
        out.append((ext, nodes))
    return out


def _edge_text(ext: EdgeSupport, n: int) -> str:
    held = ", ".join(f"u{axis} = {value:g}" for axis, value in (("x", ext.ux), ("y", ext.uy), ("z", ext.uz))
                     if value is not None)
    return f"{held} on the {n} nodes of the edge between '{ext.between[0]}' and '{ext.between[1]}'"


def _edge_check(ext: EdgeSupport, nodes: np.ndarray, tolerance: float) -> Callable[[ResultSet], str | None]:
    def check(result: ResultSet) -> str | None:
        seen = False
        for step in result.steps:
            u = step.node_fields.get("displacement")
            if u is None:
                continue
            seen = True
            scale = float(np.abs(u).max()) or 1.0
            for column, value in enumerate((ext.ux, ext.uy, ext.uz)):
                if value is None:
                    continue
                worst = float(np.abs(np.asarray(u)[nodes, column] - value).max())
                if worst > tolerance * scale + abs(value) * tolerance:
                    return (f"the edge support between '{ext.between[0]}' and '{ext.between[1]}' is not in the result: "
                            f"u{'xyz'[column]} is off by {worst:.3g} m there in step {step.index} "
                            f"(largest displacement {scale:.3g})")
        return None if seen else "the result has no displacement field to confirm the edge support with"

    return check


# -------------------------------------------------------------------------------- temperature field
def _temperature(case: BenchmarkCase, mesh: Mesh) -> tuple[TemperatureField, np.ndarray] | None:
    fields = [e for e in case.extensions if isinstance(e, TemperatureField)]
    if not fields:
        return None
    if len(fields) > 1:
        raise NotRun("the case gives more than one temperature field", code="extension_ambiguous")
    x, y, z = mesh.nodes[:, 0], mesh.nodes[:, 1], mesh.nodes[:, 2]
    values = np.asarray(fields[0].kelvin(x, y, z), dtype=np.float64) + np.zeros(mesh.n_nodes)
    if not np.isfinite(values).all():
        raise NotRun("the case's temperature field is not finite at every node", code="extension_bad_field")
    return fields[0], values


def _temperature_check(values: np.ndarray) -> Callable[[ResultSet], str | None]:
    def check(result: ResultSet) -> str | None:
        fields = [s.node_fields["temperature"] for s in result.steps if "temperature" in s.node_fields]
        if not fields:
            return "the result has no temperature field to confirm the prescribed temperatures with"
        worst = float(np.abs(np.asarray(fields[-1], dtype=np.float64) - values).max())
        if worst > TEMPERATURE_TOLERANCE_K:
            return f"the result's temperatures differ from the prescribed field by up to {worst:.3g} K"
        return None

    return check


# ------------------------------------------------------------------------------------- in-house
#: The extensions this module can apply. A case that carries any other kind waits: it is never run without it.
KNOWN_EXTENSIONS = (EdgeSupport, TemperatureField, MomentLoad)


def _kind(ext: Any) -> str:
    return str(getattr(ext, "kind", type(ext).__name__))


def unknown_extensions(case: BenchmarkCase) -> list[str]:
    """Kinds of the case's extensions that the harness has no way to apply."""
    return sorted({_kind(e) for e in case.extensions if not isinstance(e, KNOWN_EXTENSIONS)})


def _refuse_unknown(case: BenchmarkCase) -> None:
    kinds = unknown_extensions(case)
    if kinds:
        raise NotRun(f"waiting: the case needs {', '.join(repr(k) for k in kinds)}, which the study contract cannot "
                     "express and the harness cannot apply; it is not run without it", code="extension_unknown")


def prepare_inhouse(case: BenchmarkCase, mesh: Mesh, study: StudySpec,
                    face_ids: Callable[[Sequence[str]], list[int]]) -> Applied:
    """The mesh, study and runner arguments that carry the case's extensions into the in-house runner."""
    _refuse_unknown(case)
    applied = Applied(mesh=mesh, study=study)
    if any(isinstance(e, MomentLoad) for e in case.extensions):
        raise NotRun("the case needs a moment on a rigid coupling of a face; the in-house solvers have no rigid "
                     "coupling (a moment on a face that stays free to warp is a load of the study: "
                     "fea.core.study.MomentLoad)", code="extension_moment_unsupported")
    edges = _edge_sets(case, mesh, face_ids)
    if edges:
        first = int(mesh.face_ids().max()) + 1
        extra = {first + k: nodes for k, (_, nodes) in enumerate(edges)}
        applied.mesh = EdgeFaceMesh(nodes=mesh.nodes, tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris,
                                    tri_face=mesh.tri_face, tri_tet=mesh.tri_tet, tri_local=mesh.tri_local,
                                    meta=mesh.meta, edge_faces=extra)
        supports = list(study.supports)
        for fid, (ext, nodes) in zip(extra, edges, strict=True):
            supports.append(Displacement(faces=FacesById(ids=[fid]), ux=ext.ux, uy=ext.uy, uz=ext.uz))
            applied.how.append(f"edge support: {_edge_text(ext, nodes.size)}, given to the in-house runner as a "
                               f"displacement support on an extra face id ({fid}) that stands for those nodes")
            applied.checks.append(_edge_check(ext, nodes, EDGE_TOLERANCE_INHOUSE))
        applied.study = study.model_copy(update={"supports": supports})
    field_ = _temperature(case, mesh)
    if field_ is not None:
        ext, values = field_
        if study.type != StudyType.THERMAL_STRESS:
            raise NotRun(f"a prescribed temperature field needs a thermal stress study; this one is {study.type.value}",
                         code="extension_temperature_unsupported")
        applied.run_kwargs["temperature"] = values
        applied.how.append(f"temperature field: T = {ext.expression} ({ext.unit}) evaluated at the {mesh.n_nodes} nodes "
                           f"({values.min():.2f} to {values.max():.2f} K) and passed as run_study(temperature=)")
        applied.checks.append(_temperature_check(values))
    return applied


# -------------------------------------------------------------------------------------- CalculiX
def _id_lines(ids: np.ndarray) -> str:
    numbers = [str(int(i) + 1) for i in ids]  # deck ids are mesh index + 1
    return "".join(", ".join(numbers[i:i + SET_ENTRIES_PER_LINE]) + "\n"
                   for i in range(0, len(numbers), SET_ENTRIES_PER_LINE))


def _insert_in_steps(step_text: str, cards: str) -> str:
    """Put ``cards`` into every step, before its first output request."""
    out: list[str] = []
    inside = placed = False
    for line in step_text.splitlines():
        key = line.strip().upper()
        if key.startswith("*STEP"):
            inside, placed = True, False
        elif inside and not placed and key.startswith(OUTPUT_CARDS):
            out.append(cards.rstrip("\n"))
            placed = True
        if key.startswith("*END STEP"):
            inside = False
        out.append(line)
    return "\n".join(out) + "\n"


def _fmt(value: float) -> str:
    text = repr(float(value))
    return text if len(text) <= 20 else f"{float(value):.13g}"


@dataclass
class _Deck:
    study: StudySpec
    model_cards: str = ""
    step_cards: str = ""
    how: list[str] = field(default_factory=list)
    checks: list[Callable[[ResultSet], str | None]] = field(default_factory=list)
    node_output_set: bool = False  # write results for the mesh's own nodes only
    output_points: list[float] = field(default_factory=list)  # load factors a result must be written at


def _ccx_deck(case: BenchmarkCase, mesh: Mesh, study: StudySpec, materials: Mapping[int, Any],
              face_ids: Callable[[Sequence[str]], list[int]]) -> _Deck:
    from fea.ccx import names

    deck = _Deck(study=study)
    for k, (ext, nodes) in enumerate(_edge_sets(case, mesh, face_ids), start=1):
        if any(v not in (None, 0.0) for v in (ext.ux, ext.uy, ext.uz)):
            raise NotRun("the harness writes only zero-valued edge supports into a CalculiX deck",
                         code="extension_edge_value")
        name = f"{EDGE_SET_PREFIX}{k}"
        deck.model_cards += f"*NSET, NSET={name}\n" + _id_lines(nodes) + "*BOUNDARY\n"
        deck.model_cards += "".join(f"{name}, {dof}, {dof}\n" for dof, v in ((1, ext.ux), (2, ext.uy), (3, ext.uz))
                                    if v is not None)
        deck.how.append(f"edge support: {_edge_text(ext, nodes.size)}, written as a node set with *BOUNDARY before "
                        "the first step of a harness-written deck")
        deck.checks.append(_edge_check(ext, nodes, EDGE_TOLERANCE_FRD))

    field_ = _temperature(case, mesh)
    if field_ is not None:
        ext, values = field_
        if study.type != StudyType.THERMAL_STRESS or study.thermal:
            raise NotRun("the harness writes a prescribed temperature field only for a thermal stress study "
                         "without thermal conditions", code="extension_temperature_unsupported")
        # the stress state under given temperatures is a static step: no heat transfer step is solved
        deck.study = study.model_copy(update={"type": StudyType.STATIC})
        deck.model_cards += (f"*INITIAL CONDITIONS, TYPE=TEMPERATURE\n{names.ALL_NODES}, "
                             f"{_fmt(study.reference_temperature)}\n")
        deck.step_cards += "*TEMPERATURE\n" + "".join(f"{i + 1}, {_fmt(t)}\n" for i, t in enumerate(values))
        deck.step_cards += "*NODE FILE\nNT\n"
        deck.how.append(f"temperature field: T = {ext.expression} ({ext.unit}) at the {mesh.n_nodes} nodes "
                        f"({values.min():.2f} to {values.max():.2f} K), written as *TEMPERATURE in a static step of a "
                        f"harness-written deck; stress-free at {study.reference_temperature:g} K")
        deck.checks.append(_temperature_check(values))

    moments = [e for e in case.extensions if isinstance(e, MomentLoad)]
    if len(moments) > 1:
        raise NotRun("the case gives more than one moment load", code="extension_ambiguous")
    if moments:
        ext = moments[0]
        if ext.coupling != "rigid":
            raise NotRun(f"the harness writes rigid couplings only, not '{ext.coupling}'", code="extension_coupling")
        if study.type != StudyType.NONLINEAR_STATIC:
            raise NotRun("the harness writes a moment load only into a nonlinear static deck",
                         code="extension_moment_unsupported")
        ids = face_ids(ext.faces)
        if len(ids) != 1:
            raise NotRun("the harness couples exactly one face to a moment", code="extension_moment_unsupported")
        tris = mesh.face_tris(ids)
        areas, _ = mesh.tri_areas_normals(tris)
        centres = mesh.nodes[mesh.tris[tris][:, :3]].mean(axis=1)
        centroid = (areas[:, None] * centres).sum(axis=0) / areas.sum()
        ref, rot = mesh.n_nodes + 1, mesh.n_nodes + 2
        point = ", ".join(_fmt(c) for c in centroid)
        deck.node_output_set = True
        deck.model_cards += (f"*NODE\n{ref}, {point}\n{rot}, {point}\n"
                             f"*RIGID BODY, NSET={names.face_node_set(ids[0])}, REF NODE={ref}, ROT NODE={rot}\n")
        deck.step_cards += "*CLOAD\n" + "".join(f"{rot}, {dof}, {_fmt(m)}\n"
                                                for dof, m in enumerate(ext.vector, start=1) if m != 0.0)
        # results exactly at every load factor a target reads, and at the end
        asked = {float(t.extraction.at) for t in case.targets
                 if isinstance(getattr(t.extraction, "at", None), (int, float))}
        even = {round(k / EVEN_OUTPUT_FRAMES, 12) for k in range(1, EVEN_OUTPUT_FRAMES + 1)}
        deck.output_points = sorted({p for p in asked if 0.0 < p < 1.0} | even)
        deck.how.append(f"moment {tuple(float(f'{m:.6g}') for m in ext.vector)} N m on face '{ext.faces[0]}': "
                        "*RIGID BODY on the face's nodes with a reference and a rotation node at its centroid and "
                        "*CLOAD on the rotation node, in a harness-written deck; results written at load factors "
                        f"{', '.join(f'{p:g}' for p in deck.output_points)} (*TIME POINTS), automatic increments")
        deck.checks.append(_moment_check(mesh, study, np.asarray(ext.vector, dtype=np.float64)))
    return deck


def _moment_check(mesh: Mesh, study: StudySpec, moment: np.ndarray) -> Callable[[ResultSet], str | None]:
    def check(result: ResultSet) -> str | None:
        from fea.core.study import Fixed
        from fea.results.query import face_resultant

        steps = [s for s in result.steps if "reaction_force" in s.node_fields and "displacement" in s.node_fields]
        fixed = [i for s in study.supports if isinstance(s, Fixed) for i in s.faces.ids]
        if not steps or not fixed:
            return "the result has no support reactions to confirm the applied moment with"
        last = steps[-1]
        deformed = Mesh(nodes=mesh.nodes + np.asarray(last.node_fields["displacement"]), tets=mesh.tets,
                        tet_body=mesh.tet_body, tris=mesh.tris, tri_face=mesh.tri_face, tri_tet=mesh.tri_tet,
                        tri_local=mesh.tri_local)
        got = np.asarray(face_resultant(deformed, last.node_fields["reaction_force"], fixed)["moment"], dtype=np.float64)
        want = -moment * float(last.value)
        if np.abs(got - want).max() > MOMENT_TOLERANCE * float(np.abs(moment).max()):
            return (f"the support returns a moment of {got.round(3).tolist()} N m at load factor {float(last.value):g}, "
                    f"not the {want.round(3).tolist()} N m that balances the applied moment")
        return None

    return check


def _last_converged(sta_path: Path) -> float | None:
    """Largest step time of a converged increment in a CalculiX ``.sta`` file (attempts marked U did not converge)."""
    if not sta_path.is_file():
        return None
    best = None
    for line in sta_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 7 or not parts[0].isdigit() or parts[2].upper().endswith("U"):
            continue
        try:
            value = float(parts[5])
        except ValueError:
            continue
        best = value if best is None else max(best, value)
    return best


def run_ccx_extended(case: BenchmarkCase, mesh: Mesh, study: StudySpec, materials: Mapping[int, Any],
                     face_ids: Callable[[Sequence[str]], list[int]], *, workdir: str | Path, threads: int | None = None,
                     timeout: float | None = None, cancel: Any = None, progress: Any = None,
                     jobname: str = "job") -> tuple[ResultSet, list[str]]:
    """Solve a case with extensions in CalculiX from a harness-written deck; returns the result and what was applied.

    Raises ``NotRun`` when an extension cannot be written or is not found in the result.
    """
    from fea.ccx import _reactions as rx
    from fea.ccx.frd import read_frd, to_result_steps
    from fea.ccx.model import write_deck
    from fea.ccx.runner import ccx_version, run_ccx
    from fea.ccx.steps_nonlinear import NONLINEAR_TYPES
    from fea.core.errors import SolverError

    _refuse_unknown(case)
    started = time.perf_counter()
    deck = _ccx_deck(case, mesh, study, materials, face_ids)
    nonlinear = deck.study.type in NONLINEAR_TYPES
    if nonlinear:
        from fea.ccx.steps_nonlinear import build_steps as build_nonlinear

        built = build_nonlinear(deck.study, mesh, materials)
        model_cards, step_text = built.model_cards, built.step_text
    else:
        from fea.ccx.steps_linear import build_steps

        text = build_steps(deck.study, mesh, materials)
        at = text.upper().find("*STEP")
        model_cards, step_text = text[:at], text[at:]
    if deck.step_cards:
        step_text = _insert_in_steps(step_text, deck.step_cards)
    node_file = "*NODE FILE"
    if deck.node_output_set:
        # the extra coupling nodes are not mesh nodes: keep them out of the result file
        from fea.ccx import names

        node_file += f", NSET={names.ALL_NODES}"
    if deck.output_points:
        points = f", TIME POINTS={TIME_POINTS_NAME}"
        node_file += points
        step_text = step_text.replace("*EL FILE\n", f"*EL FILE{points}\n")
        times = [_fmt(p) for p in deck.output_points]
        model_cards += f"*TIME POINTS, NAME={TIME_POINTS_NAME}\n" + "".join(
            ", ".join(times[i:i + TIME_POINTS_PER_LINE]) + "\n" for i in range(0, len(times), TIME_POINTS_PER_LINE))
    step_text = step_text.replace("*NODE FILE\n", node_file + "\n")
    run_dir = Path(workdir)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_deck(run_dir / f"{jobname}.inp", mesh, deck.study, materials, model_cards + deck.model_cards + step_text)
    build = deck.study.solver.ccx_build
    complete, reached, stop_note = True, None, None
    try:
        run = run_ccx(run_dir, jobname, build=build, threads=threads, timeout=timeout, cancel=cancel,
                      progress=progress, total_time=1.0 if nonlinear else None)
    except SolverError as exc:
        if not nonlinear or not (run_dir / f"{jobname}.frd").is_file():
            raise
        complete, stop_note = False, exc.message
        run = None
    frd = read_frd(run_dir / f"{jobname}.frd", strict=complete)
    supports = rx.support_map(mesh, study.supports) if study.supports else None
    steps = to_result_steps(frd, mesh, kind="increment" if nonlinear else "auto",
                            supported=None if supports is None else supports.mask)
    if not complete:
        # a run that stops writes its last, unconverged state as the final frame: it is not a result
        steps = steps[:-1]
        reached = _last_converged(run_dir / f"{jobname}.sta")
        if reached is None and steps:
            reached = float(steps[-1].value)
    if not steps:
        raise NotRun("CalculiX wrote no converged result for the harness-written deck"
                     + (f": {stop_note}" if stop_note else ""), code="ccx_no_result")
    wall = time.perf_counter() - started
    summary = {"study_type": study.type.value, "completed": complete, "harness_deck": True}
    if reached is not None:
        summary["reached"] = reached
    checks = []
    if stop_note:
        checks.append(Check(name="ccx_run", status="fail", message=f"CalculiX stopped early: {stop_note}"[:400]))
    result = ResultSet(
        study=study.model_dump(mode="json"), steps=steps,
        provenance=Provenance(backend=f"ccx-{build}", linear_solver=getattr(run, "solver", None), precision="fp64",
                              device="cpu", n_nodes=mesh.n_nodes, n_elements=mesh.n_tets,
                              timings={"total": wall, "solve": getattr(run, "wall_time", wall)},
                              versions={"calculix": ccx_version(build)}, threads=getattr(run, "threads", threads),
                              build=build, notes=["harness-written deck: results read from the .frd file"]),
        summary=summary, checks=checks,
    )
    problems = [p for p in (check(result) for check in deck.checks) if p]
    if problems:
        raise NotRun("the extension could not be confirmed in the CalculiX result: " + "; ".join(problems),
                     code="extension_not_confirmed")
    return result, deck.how


def has_extensions(case: BenchmarkCase) -> bool:
    return bool(case.extensions)


def describe(case: BenchmarkCase) -> list[str]:
    """One line per extension of the case, for listings."""
    out = []
    for ext in case.extensions:
        if isinstance(ext, EdgeSupport):
            out.append(f"edge support between '{ext.between[0]}' and '{ext.between[1]}'")
        elif isinstance(ext, TemperatureField):
            out.append(f"temperature field T = {ext.expression} ({ext.unit})")
        elif isinstance(ext, MomentLoad):
            out.append(f"moment on '{', '.join(ext.faces)}' ({ext.coupling} coupling)")
        else:
            out.append(f"'{_kind(ext)}' (the harness cannot apply it: the case waits)")
    return out


__all__ = ["KNOWN_EXTENSIONS", "Applied", "EdgeFaceMesh", "NotRun", "describe", "edge_nodes", "has_extensions",
           "prepare_inhouse", "run_ccx_extended", "unknown_extensions"]
