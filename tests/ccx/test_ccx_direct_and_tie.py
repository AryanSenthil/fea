"""CalculiX: a tie that moved nodes names its way out, fixed increments are not said to be cut back, and a modal result says how many
modes it found. Since the fourth round a tie left to its default is run again as a stiff contact (``test_ccx_fourth_round.py``); the
way out is still named for a tie that was asked for by name."""

from __future__ import annotations

import pytest
from test_steps_nonlinear_helpers import two_blocks

from fea.ccx import run_ccx_study
from fea.ccx.extras import unused_settings
from fea.ccx.solve import MESH_MISMATCH, _tie_advice
from fea.core.errors import SolverError
from fea.core.geometry import FacesById
from fea.core.materials import get_material
from fea.core.study import (
    BodiesById,
    Contact,
    Fixed,
    ForceLoad,
    MaterialAssignment,
    ModalOptions,
    NonlinearOptions,
    SolverOptions,
    StudySpec,
    TransientOptions,
)
from fea.core.testing import box_mesh
from fea.studies.assumptions import collect_assumptions

THREADS = 4
BAR = box_mesh((0.2, 0.02, 0.01), (10, 2, 2))  # faces: x0 1, x1 2, y0 3, y1 4, z0 5, z1 6
STEEL = get_material("steel")


def faces(*ids: int) -> FacesById:
    return FacesById(ids=list(ids))


def study(kind: str, *, extra: dict | None = None, bodies=(1,), **changes) -> StudySpec:
    base = {"name": "bar", "type": kind, "materials": [MaterialAssignment(material="steel", bodies=BodiesById(ids=list(bodies)))],
            "supports": [Fixed(faces=faces(1))], "loads": [ForceLoad(faces=faces(2), vector=(0.0, 0.0, -10.0))],
            "solver": SolverOptions(backend="ccx", threads=THREADS, extra=extra or {})}
    return StudySpec(**{**base, **changes})


def increments(spec: StudySpec) -> list[tuple[str, str]]:
    return [(a.source, a.text) for a in collect_assumptions(spec, mesh=BAR, engine="ccx") if "ncrement" in a.text and "is accepted when" not in a.text]


# ------------------------------------------------------------------------------------------- the tie
def cubes(gap: float, extra: dict | None = None):
    """Two 10 mm cubes with 2.5 mm and 2 mm elements, bonded where they meet; the upper one stands ``gap`` above the lower."""
    mesh = two_blocks(side=0.01, height=0.01, lower=(4, 4, 4), upper=(5, 5, 4), gap=gap)
    spec = study("nonlinear_static", extra=extra, bodies=(1, 2), supports=[Fixed(faces=faces(5))],
                 loads=[ForceLoad(faces=faces(12), vector=(0.0, 0.0, 100.0))], contacts=[Contact(kind="bonded", faces_a=faces(6), faces_b=faces(11))])
    return mesh, spec


@pytest.mark.ccx
def test_a_tie_that_moved_nodes_names_tied_contact_which_works_there(tmp_path):
    """Faces 5 µm apart are inside the tolerance of a tie: CalculiX moves the nodes of one side, and its result then does not fit the mesh.
    Before, the hint held only the folder and the log."""
    mesh, spec = cubes(5.0e-6, {"ccx_contact_bonded_method": "tie"})  # changed in the fourth round: asked for by name, else it is run again
    with pytest.raises(SolverError) as caught:
        run_ccx_study(mesh, spec, {1: STEEL, 2: STEEL}, workdir=tmp_path / "tie")
    assert caught.value.code == MESH_MISMATCH and "of the result file is at" in caught.value.message
    hint = caught.value.hint
    assert hint.startswith("The bonded contact contacts[0] is written as a tie, and CalculiX moves the nodes of one side of a tie onto the other side")
    assert "set solver.extra['ccx_contact_bonded_method'] to 'tied_contact' and run again." in hint
    assert "Last lines of the CalculiX log" in hint  # the folder and the log still follow
    # the way out that the hint names does work on this mesh
    mesh, spec = cubes(5.0e-6, {"ccx_contact_bonded_method": "tied_contact"})
    result = run_ccx_study(mesh, spec, {1: STEEL, 2: STEEL}, workdir=tmp_path / "tied")
    assert [row["method"] for row in result.provenance.contact_methods] == ["tied_contact"]
    assert result.summary["max_displacement"] > 0.0


@pytest.mark.ccx
def test_faces_that_lie_on_each_other_are_tied_as_before(tmp_path):
    mesh, spec = cubes(0.0)
    result = run_ccx_study(mesh, spec, {1: STEEL, 2: STEEL}, workdir=tmp_path)
    assert [row["method"] for row in result.provenance.contact_methods] == ["tie"]


def test_the_advice_is_for_a_tie_and_for_that_error_only():
    moved = SolverError("node 7 of the result file is at ..., the mesh has ...", code=MESH_MISMATCH)
    tie, pair, shared = {"index": 0, "method": "tie"}, {"index": 1, "method": "tied_contact"}, {"index": 2, "method": "shared_nodes"}
    assert _tie_advice(moved, [tie]).startswith("The bonded contact contacts[0] is written as a tie")
    assert _tie_advice(moved, [pair, {"index": 3, "method": "tie"}, tie]).startswith("The bonded contact contacts[3] and contacts[0] is written as a tie")
    assert _tie_advice(moved, [pair, shared]) == "" and _tie_advice(moved, []) == ""
    assert _tie_advice(SolverError("cut off", code="frd_truncated"), [tie]) == ""


# --------------------------------------------------------------------------------- fixed increments
FIXED = ("owner", "The load is followed in increments of a fixed size with Newton iterations (ccx_direct): none is cut back or grown.")


def test_fixed_increments_are_not_said_to_be_cut_back():
    """Before: 'Increments may be cut back to 1e-06 of the step' and 'an increment that does not converge is cut back' beside
    'Increments are fixed (ccx_direct): none is cut back or grown.'"""
    rows = increments(study("nonlinear_static", extra={"ccx_direct": True}))
    assert rows == [FIXED, ("default", "The first increment is 0.1 of the step (the default)."), ("default", "At most 500 increments are taken (the default).")]
    assert not any("cut back to" in text or "converge is cut back" in text or "largest increment" in text for _, text in rows)
    # without the option the rows are the old ones
    free = [text for _, text in increments(study("nonlinear_static"))]
    assert "Increments may be cut back to 1e-06 of the step (the default)." in free and "The largest increment is 1 of the step (the default)." in free
    assert "The load is followed in increments with Newton iterations; an increment that does not converge is cut back." in free
    assert not any("fixed size" in text for text in free)
    # an implicit dynamic event with fixed increments
    event = [text for _, text in increments(study("dynamic", extra={"ccx_direct": True}, transient=TransientOptions(duration=1.0e-3)))]
    assert FIXED[1] in event and not any("cut back to" in text or "converge is cut back" in text for text in event)


def test_limits_on_the_increment_that_fixed_increments_leave_unused_are_named():
    limits = NonlinearOptions(min_increment=1.0e-3, max_increment=0.5)
    why = "solver.extra['ccx_direct'] keeps every increment at the first one"
    fixed = study("nonlinear_static", extra={"ccx_direct": True}, nonlinear=limits)
    assert unused_settings(fixed) == {"nonlinear.min_increment = 0.001": why, "nonlinear.max_increment = 0.5": why}
    rows = increments(fixed)
    assert ("engine", f"nonlinear.min_increment = 0.001 was given and is not used: {why}.") in rows
    assert ("engine", f"nonlinear.max_increment = 0.5 was given and is not used: {why}.") in rows
    assert not any(text.endswith("(as given).") and ("cut back" in text or "largest" in text) for _, text in rows)
    # they act without the option, and in a model with nothing nonlinear the other reason is given
    assert unused_settings(study("nonlinear_static", nonlinear=limits)) == {}
    assert ("owner", "Increments may be cut back to 0.001 of the step (as given).") in increments(study("nonlinear_static", nonlinear=limits))
    linear = unused_settings(fixed, linear_model=True)
    assert set(linear) == {"nonlinear.min_increment = 0.001", "nonlinear.max_increment = 0.5", "solver.extra['ccx_direct'] = True"} and why not in linear.values()


@pytest.mark.ccx
def test_a_run_with_fixed_increments_says_so_once(tmp_path):
    spec = study("nonlinear_static", extra={"ccx_direct": True}, nonlinear=NonlinearOptions(initial_increment=0.5, min_increment=1.0e-3))
    result = run_ccx_study(BAR, spec, {1: STEEL}, workdir=tmp_path)
    texts = [a.text for a in result.assumptions]
    assert texts.count(FIXED[1]) == 1 and not any("cut back to" in t or "converge is cut back" in t for t in texts)
    assert "nonlinear.min_increment = 0.001" in result.provenance.settings_not_used
    assert result.provenance.ccx_increments == 2  # two increments of half the load each: the first one, kept


# ------------------------------------------------------------------------------------------- modes
@pytest.mark.ccx
def test_a_modal_result_says_how_many_modes_were_asked_for_and_found(tmp_path):
    """The bar has two modes below 500 Hz. Before: 'The first 4 modes are computed (as given); higher modes are not reported.'"""
    spec = study("modal", loads=[], modal=ModalOptions(n_modes=4, max_frequency=500.0))
    result = run_ccx_study(BAR, spec, {1: STEEL}, workdir=tmp_path / "few")
    assert (result.summary["modes_requested"], result.summary["modes_found"]) == (4, 2) and max(result.summary["frequencies_hz"]) < 500.0
    rows = [(a.source, a.text) for a in result.assumptions if "modes" in a.text and "asked for" in a.text or a.text.startswith("The first")]
    assert rows == [("owner", "4 modes were asked for (as given); 2 lie below 500 Hz.")]
    # all four are found without the limit, and the row says so in the old words
    spec = study("modal", loads=[], modal=ModalOptions(n_modes=4))
    result = run_ccx_study(BAR, spec, {1: STEEL}, workdir=tmp_path / "all")
    assert result.summary["modes_found"] == 4
    assert [a.text for a in result.assumptions if a.text.startswith("The first")] == ["The first 4 modes are computed (as given); higher modes are not reported."]
