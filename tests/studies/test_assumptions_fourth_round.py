"""Assumption rows, fourth round: gravity on a part that falls is no sudden step, the in-house modal row says how many modes
were found, a local size the mesh got from a face rule is not called unused, and a mesh setting written at its default is."""

from __future__ import annotations

from test_assumptions_run import ALU, F, bar, make, meshed, said

from fea.core.results import Provenance
from fea.core.study import (
    Gravity,
    InitialVelocity,
    LocalSize,
    MeshRecipe,
    ModalOptions,
    SolverOptions,
    TransientOptions,
)
from fea.studies.assumptions import collect_assumptions, mesh_settings_not_used, settings_not_used
from fea.studies.run import run_study

EXPLICIT = TransientOptions(duration=1.0e-4, scheme="explicit")
SUDDEN = "acts at its full size from time zero, as a sudden step; the response can overshoot to about twice the static one."
FALLS = ("(gravity) acts at its full size from time zero. The part is not at rest on a support then, so it falls under it and there is "
         "no rest position it could overshoot.")


# ------------------------------------------------------------------------------------------- a drop
def test_gravity_on_a_part_that_falls_is_not_called_a_sudden_step():
    """Before: the card of a drop said 'loads[0] acts ... as a sudden step; the response can overshoot to about twice the static one'."""
    drop = make("dynamic", supports=[], loads=[Gravity()], transient=EXPLICIT, initial_velocity=[InitialVelocity(velocity=(0.0, 0.0, -1.0))])
    text = said(collect_assumptions(drop), "load")
    assert f"With no amplitude given, loads[0] {FALLS}" in text and "sudden step" not in text
    free = make("dynamic", supports=[], loads=[Gravity()], transient=EXPLICIT)  # nothing holds it: it falls from rest
    assert f"loads[0] {FALLS}" in said(collect_assumptions(free), "load") and "sudden step" not in said(collect_assumptions(free), "load")


def test_gravity_on_a_part_that_is_held_and_every_other_load_still_start_as_a_sudden_step():
    held = make("dynamic", loads=[Gravity()], transient=EXPLICIT)
    text = said(collect_assumptions(held), "load")
    assert f"With no amplitude given, loads[0] {SUDDEN}" in text and "falls under it" not in text
    # a force beside the gravity of a drop: the force is the sudden step, the gravity is not
    both = make("dynamic", supports=[], transient=EXPLICIT, loads=[make("static").loads[0], Gravity()],
                initial_velocity=[InitialVelocity(velocity=(0.0, 0.0, -1.0))])
    text = said(collect_assumptions(both), "load")
    assert f"With no amplitude given, loads[0] {SUDDEN}" in text and f"With no amplitude given, loads[1] {FALLS}" in text
    # a quasi-static event ramps everything, as before
    slow = said(collect_assumptions(make("quasi_static", loads=[Gravity()], transient=TransientOptions(duration=1.0))), "load")
    assert "With no amplitude given, loads[0] ramps linearly from zero to its full size over the event." in slow and "falls" not in slow


# ------------------------------------------------------------------------------------------- modes found
def test_the_in_house_modal_row_says_how_many_modes_were_found():
    """Before: 'The first 4 modes are computed (as given) ... Fewer are reported when fewer lie in the frequency range given.'"""
    study = make("modal", loads=[], modal=ModalOptions(n_modes=4, max_frequency=1000.0), solver=SolverOptions(backend="inhouse", device="cpu"))
    result = run_study(bar(), study, {1: ALU}, backend="inhouse", confidence=False)
    found = result.summary["n_modes"]
    assert 0 < found < 4  # the bar has its first two bending modes near 410 Hz and the next near 2.5 kHz
    row = [a.text for a in result.assumptions if "modes were asked for" in a.text]
    assert row == [f"4 modes were asked for (as given); {found} {'lies' if found == 1 else 'lie'} below 1000 Hz."]
    assert not any(a.text.startswith("The first 4 modes are computed") for a in result.assumptions)


# ------------------------------------------------------------------------- a local size by a face rule
def by_rule(mesh):
    """The record of a mesh whose local size was given by a rule: the recipe keeps the rule, ``resolved`` the faces it chose."""
    meta = {**mesh.meta, "recipe": {**mesh.meta["recipe"]}}
    meta["recipe"]["refinements"] = [{"faces": {"by": "cylinder", "radius": 0.006, "axis": None, "holes_only": True, "tolerance": 1e-6},
                                      "size": mesh.meta["recipe"]["refinements"][0]["size"]}]
    assert meta["resolved"]["refinements"] == [{"face_ids": [1], "size": 0.001}]
    return meta


def test_a_local_size_the_mesh_got_from_a_face_rule_is_not_called_unused():
    """Before: 'mesh.refinements (1) (the mesh of this run was made without these sizes on faces)' beside the row
    'The element size is 1 mm on face 1 (as given)': study.run hands the study the mesh's own recipe with the rule settled to ids."""
    settled = MeshRecipe(size="5 mm", refinements=[LocalSize(faces=F(1), size="1 mm")])
    mesh, _ = meshed(settled)
    mesh.meta = by_rule(mesh)
    assert mesh_settings_not_used(settled, mesh.meta) == {}
    rows = collect_assumptions(make("static", mesh=settled), mesh=mesh)
    assert "were not used" not in said(rows) and "The element size is 1 mm on face 1 (as given)." in said(rows, "mesh")
    assert settings_not_used(make("static", mesh=settled), Provenance(backend="inhouse-cpu"), mesh_meta=mesh.meta) == {}
    # a local size the mesh does not have is still named: another face, or another size on the same face
    for other in (LocalSize(faces=F(2), size="1 mm"), LocalSize(faces=F(1), size="2 mm")):
        asked = MeshRecipe(size="5 mm", refinements=[other])
        assert mesh_settings_not_used(asked, mesh.meta) == {"mesh.refinements (1)": "the mesh of this run was made without these sizes on faces"}


# ------------------------------------------------------------------------- a default that was written
def test_a_mesh_setting_written_at_its_default_is_named_when_the_caller_says_it_was_written():
    """mesh.fidelity 'accurate' written in the study, run on a quick mesh: only the card of the study command knew."""
    mesh, _ = meshed(MeshRecipe(fidelity="quick"))
    plain = MeshRecipe()
    assert plain.fidelity == "accurate"
    assert mesh_settings_not_used(plain, mesh.meta) == {}  # nothing says it was written: a default is a default
    named = {"mesh.fidelity = 'accurate'": "the mesh of this run was made with 'quick'"}
    assert mesh_settings_not_used(plain, mesh.meta, written=["fidelity"]) == named
    assert mesh_settings_not_used(plain, mesh.meta, written=["fidelity", "curved"]) == named  # curved is what the mesh has
    assert mesh_settings_not_used(MeshRecipe(fidelity="quick"), mesh.meta, written=["fidelity"]) == {}
    study = make("static")
    assert settings_not_used(study, Provenance(backend="inhouse-cpu"), mesh_meta=mesh.meta, mesh_written=["fidelity"]) == named
    assert settings_not_used(study, Provenance(backend="inhouse-cpu"), mesh_meta=mesh.meta) == {}
    text = said(collect_assumptions(study, mesh=mesh, mesh_written=["fidelity"]), "mesh")
    assert "The mesh settings written in the study were not used: mesh.fidelity = 'accurate' (the mesh of this run was made with 'quick')." in text
    assert "were not used" not in said(collect_assumptions(study, mesh=mesh), "mesh")
