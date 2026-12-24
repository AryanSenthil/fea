"""Ids are written in lower case: one in capitals, or with a space around it, opens nothing and passes no guard.
A study that a queued or running job still needs is not deleted.

Windows finds a folder whatever the case of its name, while the guards compare ids as text. Before the stores refused such
an id, ``geometry.delete GEO_...`` deleted a part that a mesh and a study depended on, and ``mesh.delete MESH_...`` a mesh
that a running job used.
"""

from __future__ import annotations

import pytest
from test_study_parts import ask, bar_study, own_copy, study_shop

from fea.commands import _geometryio as geometry_store
from fea.commands import _meshio as mesh_store
from fea.commands import _studyio as store
from fea.commands import study as commands
from fea.core.errors import InputError, NotFoundError


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    return study_shop(tmp_path_factory)


def refused(ws, command, **args) -> InputError:
    with pytest.raises(InputError) as caught:
        ask(ws, command, **args)
    return caught.value


def other_spellings(good: str) -> list[str]:
    return [good.upper(), good.capitalize(), f" {good}", f"{good} ", f"\t{good.upper()}\n"]


def test_an_id_in_capitals_or_with_spaces_deletes_nothing(shop, tmp_path):
    own = own_copy(shop, tmp_path)
    study_id = bar_study(own, "Depends on the part")
    for command, key, good in (("geometry.delete", "geometry_id", own.bar), ("mesh.delete", "mesh_id", own.mesh), ("study.delete", "study_id", study_id)):
        for written in other_spellings(good):
            error = refused(own.ws, command, **{key: written})
            assert error.code == f"bad_{key}" and "lower case" in error.message and f"'{good}'" in error.hint, (command, written)
    # everything is still there, and the guard of the part is still asked
    assert refused(own.ws, "geometry.delete", geometry_id=own.bar).code == "geometry_in_use"
    assert ask(own.ws, "mesh.info", mesh_id=own.mesh).mesh_id == own.mesh
    assert ask(own.ws, "study.get", study_id=study_id).study_id == study_id


def test_every_store_refuses_the_other_spellings_before_it_looks_for_a_folder(shop):
    study_id = bar_study(shop, "Looked up")
    for find, good, code in ((geometry_store.find_folder, shop.bar, "bad_geometry_id"), (mesh_store.find_folder, shop.mesh, "bad_mesh_id"),
                             (store.find_folder, study_id, "bad_study_id")):
        assert find(shop.ws, good).name == good
        for written in other_spellings(good):
            with pytest.raises(InputError) as caught:
                find(shop.ws, written)
            assert caught.value.code == code and f"'{good}'" in caught.value.hint
        with pytest.raises(InputError) as caught:
            find(shop.ws, "..\\x")
        assert caught.value.code == code and "ids look like" in caught.value.hint  # no lower-case form to offer
        with pytest.raises(NotFoundError):
            find(shop.ws, good[:-4] + "0000")
    assert store.find_anywhere(study_id.upper()) is None


def test_a_study_is_not_stored_or_run_under_an_id_in_capitals(shop):
    made = refused(shop.ws, "study.create", name="caps geo", type="static", geometry_id=shop.bar.upper(), material="steel")
    assert made.code == "bad_geometry_id" and f"'{shop.bar}'" in made.hint
    study_id = bar_study(shop, "Run in capitals")
    assert refused(shop.ws, "study.update", study_id=study_id, geometry_id=shop.bar.upper()).code == "bad_geometry_id"
    assert ask(shop.ws, "study.get", study_id=study_id).geometry_id == shop.bar
    for command in ("study.get", "study.check", "study.copy", "study.diff", "setup.render"):
        assert refused(shop.ws, command, study_id=study_id.upper()).code == "bad_study_id", command
    assert refused(shop.ws, "study.check", study_id=study_id, mesh_id=shop.mesh.upper()).code == "bad_mesh_id"
    assert refused(shop.ws, "mesh.generate", geometry_id=shop.bar.upper(), fidelity="quick").code == "bad_geometry_id"
    # the question the engine asks before it queues a run: refused at once, and never a lane for a study that is not named
    with pytest.raises(InputError) as caught:
        commands._run_needs_gpu(commands.RunArgs(study_id=study_id.upper(), mesh_id=shop.mesh))
    assert caught.value.code == "bad_study_id" and f"'{study_id}'" in caught.value.hint
    with pytest.raises(InputError) as caught:
        commands._run_needs_gpu(commands.RunArgs(study_id=study_id, mesh_id=shop.mesh.upper()))
    assert caught.value.code == "bad_mesh_id"


def test_a_study_that_a_job_still_needs_is_not_deleted(shop, tmp_path):
    """As mesh.delete: the jobs are written into the catalog and never started."""
    from fea.engine.store import Catalog

    own = own_copy(shop, tmp_path)
    used, free = bar_study(own, "Queued"), bar_study(own, "Nobody runs it")
    with Catalog(own.ws) as catalog:
        running, _ = catalog.create_job("study.run", {"study_id": used, "mesh_id": own.mesh})
        drawing, _ = catalog.create_job("setup.render", {"study_id": used})
        assert {j["job_id"] for j in store.jobs_on(own.ws, study_id=used)} == {running.id, drawing.id}
        assert store.jobs_on(own.ws, study_id=free) == []
        error = refused(own.ws, "study.delete", study_id=used)
        assert error.code == "in_use_by_job" and error.message.startswith("nothing was deleted: ") and f"study '{used}'" in error.message
        assert running.id in error.message and "cancel" in error.hint
        assert ask(own.ws, "study.get", study_id=used).study_id == used
        assert ask(own.ws, "study.delete", study_id=free).deleted
        for made in (running, drawing):
            catalog.request_cancel(made.id)
        catalog.create_job("study.delete", {"study_id": used})  # a delete that runs as a job does not wait for itself
        assert ask(own.ws, "study.delete", study_id=used).deleted
