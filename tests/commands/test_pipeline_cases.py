"""From a STEP file to a checked result through commands alone, compared with closed-form values.

    geometry.import -> mesh.generate -> study.create / study.update -> study.check -> study.run (a job) -> results.*

The part is the fixture ``cantilever_bar``: 100 x 10 x 10 mm along x, steel, written as a STEP file by OpenCascade.
Nothing here builds a study, a mesh or a result in Python: every step is a command with JSON arguments, the long ones
as jobs of ``LocalEngine``. Each comparison states its tolerance and why it is that wide; the measured differences are
those of the quick mesh (956 elements, 2,023 nodes) on the day the tests were written.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_study_parts import (
    AIM_CHARS,
    AREA,
    E_STEEL,
    FIXED,
    INERTIA,
    K_STEEL,
    LENGTH,
    NU_STEEL,
    RHO_STEEL,
    TIP_FORCE,
    TIP_LOAD,
    ask,
    bar_study,
    job,
    study_shop,
)

from fea.commands import _studyio as store
from fea.commands.study import _quality_report, _warnings, assess
from fea.core.mesh import Mesh
from fea.core.results import Check
from fea.core.workspace import Workspace
from fea.engine.registry import get_command
from fea.results.store import load_result, result_info

ALPHA_STEEL = 1.2e-5  # 1/K, the library's 'steel'
TIP = ["100 mm", 0, 0]
MID = ["50 mm", 0, 0]


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    return study_shop(tmp_path_factory)


def do(ws, name, /, **args) -> dict:
    """One command as an interface runs it: a job when the command is long-running, a direct call otherwise. The answer as JSON."""
    if get_command(name).long_running:
        done, _ = job(ws, name, **args)
        assert done.state == "succeeded", done.error
        return done.result
    return ask(ws, name, **args).model_dump(mode="json")


def run(ws, study_id, **args) -> tuple[dict, list]:
    done, events = job(ws, "study.run", study_id=study_id, **args)
    assert done.state == "succeeded", done.error
    assert len(json.dumps(done.result, ensure_ascii=False, separators=(",", ":"))) < AIM_CHARS
    return done.result, events


def probe(ws, result_id, field, point, **more):
    return ask(ws, "results.probe", result_id=result_id, fields=[field], points=[point], **more).points[0].values[field]


def headline(out) -> dict:
    return {row["name"]: row for row in out["headline"]}


# ------------------------------------------------------------------------------------------- static
def test_static_cantilever_from_a_step_file_to_a_checked_result(tmp_path):
    """The whole path in a workspace of its own, starting from the STEP file on disk."""
    from fea.geometry.fixtures import build

    ws = Workspace(tmp_path / "ws").ensure()
    part = do(ws, "geometry.import", path=str(build("cantilever_bar", tmp_path).step_path))
    assert part["may_simulate"] is True
    mesh = do(ws, "mesh.generate", geometry_id=part["geometry_id"], fidelity="quick")
    assert mesh["usable"] == "yes"
    study = do(ws, "study.create", name="Cantilever, 100 N at the tip", type="static", geometry_id=part["geometry_id"], material="steel")
    changed = do(ws, "study.update", study_id=study["study_id"], add={"supports": [FIXED], "loads": [TIP_LOAD]})
    assert changed["revision"] == 2 and changed["rule_problems"] == [] and changed["warnings"] == []
    seen = do(ws, "study.check", study_id=study["study_id"])
    assert seen["can_run"] == "yes" and seen["mesh_id"] == mesh["mesh_id"] and seen["solver"]["backend"] == "inhouse"

    done, events = job(ws, "study.run", study_id=study["study_id"], note="closed-form comparison")
    assert done.state == "succeeded", done.error
    out = done.result
    assert list(out)[:2] == ["result_id", "verdict"]  # the id and the verdict lead
    assert (out["study_id"], out["revision"], out["mesh_id"], out["type"]) == (study["study_id"], 2, mesh["mesh_id"], "static")
    result_id = out["result_id"]

    # progress the client can show: it only moves forward, names what is being done, and ends at 1
    fractions = [e.fraction for e in events if e.fraction is not None]
    assert len(events) >= 6 and fractions == sorted(fractions) and fractions[0] < 0.1 and fractions[-1] == 1.0
    said = [e.message for e in events]
    assert all(said) and "solving" in said and "storing the result" in said and said[-1] == "done"

    # tip deflection against Timoshenko beam theory: P L^3 / (3 E I) + 1.2 P L / (G A) = 0.19196 mm.
    # Tolerance 2 %: a quick mesh with two elements through the 10 mm depth, and a fully clamped face (no Poisson contraction at
    # the wall), which beam theory does not model. Measured difference: -0.9 %.
    shear = E_STEEL / (2 * (1 + NU_STEEL))
    tip = TIP_FORCE * LENGTH**3 / (3 * E_STEEL * INERTIA) + 1.2 * TIP_FORCE * LENGTH / (shear * AREA)
    ux, uy, uz = probe(ws, result_id, "displacement", TIP)
    assert uz == pytest.approx(-tip, rel=0.02) and abs(ux) < 1e-3 * tip and abs(uy) < 1e-3 * tip
    # bending stress at mid-span on the top and bottom fibres: M c / I = P (L/2) (h/2) / I = 30 MPa, tension on top for a downward load.
    # Tolerance 3 %: a nodal average on the surface of a quick mesh, half a span away from both the support and the load. Measured: -0.1 %.
    sigma = TIP_FORCE * (LENGTH / 2) * 0.005 / INERTIA
    assert probe(ws, result_id, "stress", ["50 mm", 0, "5 mm"])[0] == pytest.approx(sigma, rel=0.03)
    assert probe(ws, result_id, "stress", ["50 mm", 0, "-5 mm"])[0] == pytest.approx(-sigma, rel=0.03)
    # equilibrium: the support carries the load and its moment P L about the wall. Tolerance 1e-5 of the load: only the solver's residual.
    wall = ask(ws, "results.face", result_id=result_id, field="reaction_force", faces=[1])
    assert wall.force == pytest.approx([0.0, 0.0, TIP_FORCE], abs=1e-5 * TIP_FORCE)
    assert wall.moment == pytest.approx([0.0, -TIP_FORCE * LENGTH, 0.0], abs=1e-5 * TIP_FORCE * LENGTH)

    # the headline numbers of the answer are the same numbers
    rows = headline(out)
    assert rows["displacement_max"]["value"] == pytest.approx(tip, rel=0.02) and rows["displacement_max"]["unit"] == "m"
    assert rows["mass"]["value"] == pytest.approx(RHO_STEEL * LENGTH * AREA, rel=1e-9)  # a box is meshed exactly
    assert "(0, 0, 100) N" in rows["reactions"]["text"]
    # the peak sits on the edge of the fixed support, where no mesh converges: the answer must not hand it over as a plain number
    assert rows["von_mises_max"]["value"] > sigma and "the confidence card grades the peak stress" in rows["von_mises_max"]["text"]
    card = out["confidence"]
    assert card["status"] in ("warn", "fail") and card["fidelity"] == "quick" and out["verdict"].startswith("The run finished")
    assert "Peak von Mises stress" in out["warning_texts"][0] and "fixed support" in out["warning_texts"][0]  # told first: it is about a headline number
    assert "Peak von Mises stress" in out["verdict"] and out["warnings"] >= len(out["warning_texts"]) >= 1
    assert any(band["quantity"] == "stress" and band["band"] is None and "support" in band["text"] for band in card["bands"])  # no band is invented
    assert any(band["quantity"] == "displacement" and band["band"] is not None and "estimate" in band["text"] for band in card["bands"])
    # what the result rests on is counted, and none of it is the owner's here
    assert out["assumptions"] == sum(out["assumptions_by_source"].values()) > 10 and out["assumptions_by_source"]["owner"] == 0
    assert out["accepted"] == [] and out["solver"]["unknowns"] == 3 * out["solver"]["nodes"] and out["solver"]["device"] == "cpu"
    assert f"result_id='{result_id}'" in out["next"]

    # the stored result knows where it came from, and the study lists it
    full = ask(ws, "results.confidence", result_id=result_id)
    assert full.status == card["status"]
    record = json.loads((ws.result_dir(result_id) / "result.json").read_text(encoding="utf-8"))
    assert record["summary"]["run"] == {"study_id": study["study_id"], "study_revision": 2, "mesh_id": mesh["mesh_id"], "geometry_id": part["geometry_id"],
                                        "note": "closed-form comparison", "accepted": [], "overridden_checks": []}
    assert record["study"]["mesh"]["fidelity"] == "quick"  # the recipe of the mesh that was used, not the study's own default
    listed = do(ws, "study.get", study_id=study["study_id"])["results"]
    assert [(r["result_id"], r["revision"], r["mesh_id"], r["status"]) for r in listed] == [(result_id, 2, mesh["mesh_id"], card["status"])]
    assert do(ws, "study.list")["studies"][0]["results"] == 1

    # deleting the study keeps the result, which holds its own copy of the study
    gone = do(ws, "study.delete", study_id=study["study_id"])
    assert gone["results_kept"] == [result_id] and probe(ws, result_id, "displacement", TIP)[2] == pytest.approx(uz)


def test_every_run_adds_a_result_and_nothing_is_overwritten(shop):
    study_id = bar_study(shop, "Twice")
    first, _ = run(shop.ws, study_id)
    ask(shop.ws, "study.update", study_id=study_id, replace={"loads": [{**TIP_LOAD, "vector": [0, 0, "-200 N"]}]})
    second, _ = run(shop.ws, study_id)
    assert first["result_id"] != second["result_id"] and (first["revision"], second["revision"]) == (2, 3)
    assert probe(shop.ws, second["result_id"], "displacement", TIP)[2] == pytest.approx(2 * probe(shop.ws, first["result_id"], "displacement", TIP)[2], rel=1e-6)
    rows = ask(shop.ws, "study.get", study_id=study_id).results
    assert [(r.result_id, r.revision) for r in rows] == [(second["result_id"], 3), (first["result_id"], 2)]  # newest first


# -------------------------------------------------------------------------------------------- modal
def test_modal_cantilever_against_the_beam_frequency(shop):
    made = ask(shop.ws, "study.create", name="Bar, first modes", type="modal", geometry_id=shop.bar, material="steel")
    ask(shop.ws, "study.update", study_id=made.study_id, add={"supports": [FIXED]}, modal={"n_modes": 4})
    assert ask(shop.ws, "study.check", study_id=made.study_id).can_run == "yes"
    out, _ = run(shop.ws, made.study_id)
    found = ask(shop.ws, "results.summary", result_id=out["result_id"]).summary["frequencies"]["value"]
    # first bending frequency of a clamped-free beam (Euler-Bernoulli): f1 = (1.8751^2 / 2 pi) sqrt(E I / (rho A L^4)) = 835.5 Hz.
    # Tolerance 1.5 %: the formula leaves out shear deformation and rotary inertia, which lower f1 by about 0.3 % at L / h = 10,
    # and the mesh is the quick one. Measured difference: -0.2 %.
    f1 = 1.875104**2 / (2 * math.pi) * math.sqrt(E_STEEL * INERTIA / (RHO_STEEL * AREA * LENGTH**4))
    assert found[0] == pytest.approx(f1, rel=0.015)
    assert found[1] == pytest.approx(found[0], rel=1e-3)  # a square section bends alike about y and z: the first two modes are a pair
    # second bending pair: 6.2669 f1 by the same formula, which is an upper bound; shear lowers this stockier mode by about 4.5 %.
    assert 0.92 * 6.2669 * f1 < found[2] < 6.2669 * f1 and found[3] == pytest.approx(found[2], rel=1e-3)
    row = headline(out)["frequencies"]
    assert row["text"].startswith("Natural frequencies: ") and row["unit"] == "Hz" and row["value"] == pytest.approx(found[0])
    assert out["type"] == "modal" and out["confidence"]["status"] in ("pass", "warn")
    assert any(band["quantity"] == "frequency" for band in out["confidence"]["bands"])


# ------------------------------------------------------------------------------------------ buckling
def test_buckling_of_the_bar_as_a_column_against_euler(shop):
    made = ask(shop.ws, "study.create", name="Bar as a column", type="buckling", geometry_id=shop.bar, material="steel")
    ask(shop.ws, "study.update", study_id=made.study_id, add={"supports": [FIXED], "loads": [{**TIP_LOAD, "vector": ["-1 kN", 0, 0]}]})
    out, _ = run(shop.ws, made.study_id)
    # Euler load of a clamped-free column: pi^2 E I / (4 L^2) = 43.18 kN, so the factor on the 1 kN reference load is 43.18.
    # Tolerance 1.5 %: Euler leaves out shear flexibility (about -0.1 % here); quick mesh. Measured difference: -0.2 %.
    euler = math.pi**2 * E_STEEL * INERTIA / (4 * LENGTH**2) / 1000.0
    row = headline(out)["load_factors"]
    assert row["value"] == pytest.approx(euler, rel=0.015) and row["text"].startswith("Buckling load factors: ")
    # the load itself comes first: a factor alone says nothing without the load that it multiplies
    load = headline(out)["critical_load"]
    assert load["value"] == pytest.approx(1000.0 * row["value"]) and load["unit"] == "N" and load["text"].startswith("Critical load: force 43.") and " kN in -X on face " in load["text"]
    assert list(headline(out)).index("critical_load") < list(headline(out)).index("load_factors")
    assert "The part yields before it buckles" in out["warning_texts"][0] and "yields before it buckles" in out["verdict"]
    factors = ask(shop.ws, "results.summary", result_id=out["result_id"]).summary["load_factors"]["value"]
    assert factors[1] == pytest.approx(factors[0], rel=1e-3)  # the same square section: a pair again


def test_what_makes_a_buckling_factor_useless_is_told_before_the_small_warnings():
    small = [Check(name=f"mesh_{i}", status="warn", message=f"small thing {i}") for i in range(20)]
    big = [Check(name="buckling_mode_place", status="warn", message="a wrinkle at one spot"), Check(name="buckling_yield", status="warn", message="yields first")]
    result = SimpleNamespace(confidence=SimpleNamespace(checks=[*small, *big]), checks=[])
    texts, n = _warnings(result, [])
    assert texts[:2] == ["WARN: yields first", "WARN: a wrinkle at one spot"] and n == 22  # they were cut off the list


# -------------------------------------------------------------------------- thermal, then thermal stress
def test_steady_conduction_along_the_bar_and_the_growth_it_causes(shop):
    heat = ask(shop.ws, "study.create", name="Bar, 2 W through it", type="thermal", geometry_id=shop.bar, material="steel")
    ask(shop.ws, "study.update", study_id=heat.study_id, add={"thermal": [
        {"kind": "fixed_temperature", "faces": {"by": "name", "names": ["fixed"]}, "temperature": "20 degC"},
        {"kind": "heat_flow", "faces": {"by": "name", "names": ["load"]}, "power": "2 W"}]})
    assert ask(shop.ws, "study.check", study_id=heat.study_id).can_run == "yes"
    out, _ = run(shop.ws, heat.study_id)
    # one-dimensional conduction: T(x) = T0 + q x / (k A), 400 K/m here, so +20 K at mid-span and +40 K at the tip.
    # Tolerance 0.01 K: a linear field is inside what quadratic elements represent, so only the solver's tolerance is left.
    rise = 2.0 / (K_STEEL * AREA)
    assert probe(shop.ws, out["result_id"], "temperature", MID) == pytest.approx(293.15 + rise * LENGTH / 2, abs=0.01)
    assert probe(shop.ws, out["result_id"], "temperature", TIP) == pytest.approx(293.15 + rise * LENGTH, abs=0.01)
    wall = ask(shop.ws, "results.face", result_id=out["result_id"], field="reaction_heat", faces=[1])
    assert wall.total == pytest.approx(-2.0, abs=1e-5)  # all the heat that enters at the tip leaves through the wall
    rows = headline(out)
    assert "60.0 °C" in rows["temperature_max"]["text"] and "20.0 °C" in rows["temperature_min"]["text"]
    assert rows["temperature_max"]["value"] == pytest.approx(333.15, abs=0.01) and rows["temperature_max"]["unit"] == "K"
    assert out["solver"]["unknowns"] == out["solver"]["nodes"]  # one unknown per node

    # the same temperatures drive a stress study through 'temperature_from': the bar, held at the wall, grows freely.
    grow = ask(shop.ws, "study.create", name="Bar, growth from that heat", type="thermal_stress", geometry_id=shop.bar, material="steel")
    ask(shop.ws, "study.update", study_id=grow.study_id, add={"supports": [FIXED]}, temperature_from=out["result_id"])
    seen = ask(shop.ws, "study.check", study_id=grow.study_id)
    assert seen.can_run == "yes" and any(out["result_id"] in line for line in seen.description)
    grown, _ = run(shop.ws, grow.study_id)
    # axial growth of the tip: alpha * integral of (T - T_ref) dx = alpha * (40 K / 2) * L = 24.0 um, with T_ref = 20 degC at the wall.
    # Tolerance 1 %: the clamped face stops the cross-section from growing there, which adds a little length. Measured: +0.2 %.
    assert probe(shop.ws, grown["result_id"], "displacement", TIP)[0] == pytest.approx(ALPHA_STEEL * (rise * LENGTH / 2) * LENGTH, rel=0.01)
    assert grown["type"] == "thermal_stress" and headline(grown)["displacement_max"]["value"] == pytest.approx(24e-6, rel=0.03)

    # and as a load of a static and of a nonlinear study: the same growth. Tolerance 1e-5: the squares of the strain, about 5e-4 of
    # it, are switched off with large_deformation = false, and what is left is the solvers' and the stored single precision.
    for kind, more in (("static", {}), ("nonlinear_static", {"nonlinear": {"large_deformation": False, "plasticity": False}})):
        load = ask(shop.ws, "study.create", name=f"Bar, that heat as a load, {kind}", type=kind, geometry_id=shop.bar, material="steel")
        ask(shop.ws, "study.update", study_id=load.study_id, add={"supports": [FIXED], "loads": [{"kind": "temperature_result", "result_id": out["result_id"]}]}, **more)
        assert ask(shop.ws, "study.check", study_id=load.study_id).can_run == "yes"
        again, _ = run(shop.ws, load.study_id)
        assert probe(shop.ws, again["result_id"], "displacement", TIP)[0] == pytest.approx(
            probe(shop.ws, grown["result_id"], "displacement", TIP)[0], rel=1e-5)


# ------------------------------------------------------------------------------------------- the stored quality report
def test_the_quality_report_of_the_mesh_goes_to_the_card(shop, monkeypatch):
    """The card reads the report stored with the mesh and does not measure the elements again; a report that does not fit is not used."""
    import fea.mesh.quality as quality

    study_id = bar_study(shop, "Cantilever, stored quality")
    record = store.choose_mesh(shop.ws, shop.bar, None)
    mesh, spec = Mesh.load(record.folder / "mesh.h5"), store.open_study(shop.ws, study_id).spec
    report = _quality_report(record, mesh, spec)
    assert report is not None and report.n_tets == mesh.n_tets
    assert _quality_report(record, replace(mesh, nodes=1.001 * mesh.nodes), spec) is None  # the same counts, other face areas
    looser = {**record.meta["quality"], "thresholds": {**record.meta["quality"]["thresholds"], "poor_scaled_jacobian": 0.01}}
    for stored in (None, {}, looser):
        assert _quality_report(SimpleNamespace(meta={"quality": stored}), mesh, spec) is None

    def measured_again(*args, **kwargs):
        raise AssertionError("the elements were measured again")

    monkeypatch.setattr(quality, "mesh_quality", measured_again)
    out, _ = run(shop.ws, study_id)
    checks = {c.name: c for c in load_result(shop.ws, out["result_id"], fields=[]).confidence.checks}
    assert checks["mesh_validity"].status == "pass" and checks["mesh_quality"].status in ("pass", "warn")


# ------------------------------------------------------------------------------------------- CalculiX
@pytest.mark.ccx
def test_the_check_takes_nothing_for_granted_that_the_result_does_not_say(shop):
    study_id = bar_study(shop, "Said before and after", solver={"backend": "ccx"})
    said = {a.text for a in assess(shop.ws, study_id, shop.mesh).assumptions if a.source == "default"}
    done, _ = job(shop.ws, "study.run", study_id=study_id)
    assert done.state == "succeeded", done.error
    assert said - {a["text"] for a in result_info(shop.ws, done.result["result_id"])["confidence"]["assumptions"]} == set()


@pytest.mark.ccx
def test_the_same_static_study_on_calculix(shop):
    study_id = bar_study(shop, "Cantilever on CalculiX", solver={"backend": "ccx"})
    seen = ask(shop.ws, "study.check", study_id=study_id)
    assert seen.can_run == "yes" and (seen.solver.backend, seen.solver.device) == ("ccx", "cpu")
    out, events = run(shop.ws, study_id)
    assert "ccx" in out["solver"]["backend"].lower() or "calculix" in out["solver"]["backend"].lower()
    # the same closed form and tolerance as the in-house case; measured difference: -0.9 %.
    shear = E_STEEL / (2 * (1 + NU_STEEL))
    tip = TIP_FORCE * LENGTH**3 / (3 * E_STEEL * INERTIA) + 1.2 * TIP_FORCE * LENGTH / (shear * AREA)
    assert probe(shop.ws, out["result_id"], "displacement", TIP)[2] == pytest.approx(-tip, rel=0.02)
    assert [e.fraction for e in events if e.fraction is not None][-1] == 1.0


# ------------------------------------------------------------------------------------------ pictures
def test_the_set_up_picture_shows_the_study_on_the_part(shop, can_render):
    from pathlib import Path

    from PIL import Image

    study_id = bar_study(shop, "To be confirmed")
    shown = ask(shop.ws, "setup.render", study_id=study_id, width=640, height=480)
    assert (shown.study_id, shown.revision, shown.mesh_id) == (study_id, 2, shop.mesh)
    assert len(shown.images) >= 1 and "(0, 0, -100) N" in shown.net_load and shown.held.startswith("Supports:")
    for image in shown.images:
        with Image.open(image.path) as picture:
            assert picture.format == "PNG" and picture.size == (image.width, image.height) == (640, 480)
    tags = " ".join(shown.conditions)
    assert "S1" in tags and "L1" in tags and "fixed" in tags.lower() and "the owner" in shown.confirm
    assert "Set-up of the static study 'To be confirmed' (revision 2)" in shown.description and shown.description.endswith(".")
    again = ask(shop.ws, "setup.render", study_id=study_id, views=["top"], width=640, height=480)
    assert len(again.images) == 1 and again.images[0].path != shown.images[0].path
    assert not get_command("setup.render").long_running and not get_command("setup.render").is_destructive

    # a rule that needs the CAD shape is settled in a process of its own: the picture comes, and the engine process stays light
    ask(shop.ws, "study.update", study_id=study_id, add={"loads": [{"kind": "pressure", "faces": {"by": "nearest", "point": ["50 mm", 0, "5 mm"]}, "magnitude": "1 MPa"}]})
    nearest = ask(shop.ws, "setup.render", study_id=study_id, width=640, height=480)
    assert any(row.startswith("L2 ") and "pressure" in row.lower() for row in nearest.conditions), nearest.conditions
    assert Path(nearest.images[0].path).is_file()


_APART = """
import json, sys
from pathlib import Path
from fea.commands import _studyio as store
from fea.commands._geometryio import open_geometry
from fea.core.errors import SelectionError
from fea.core.workspace import Workspace

ws = Workspace(sys.argv[1])
spec = store.open_study(ws, sys.argv[2]).spec
model = open_geometry(ws, spec.geometry_id).model
found = store.resolve_apart(spec, model)
out = {"ids": found.study.loads[-1].faces.ids, "waiting": found.waiting, "problems": len(found.problems)}
store.SETTLE_TIMEOUT_S = 0.0
try:
    store.resolve_apart(spec, model)
except SelectionError as exc:
    out["late"] = exc.code
out["loaded"] = "OCP" in sys.modules
print(json.dumps(out))
"""


def test_a_rule_on_the_cad_shape_is_settled_without_loading_the_cad_kernel_here(shop):
    study_id = bar_study(shop, "Settled apart")
    ask(shop.ws, "study.update", study_id=study_id, add={"loads": [{"kind": "pressure", "faces": {"by": "nearest", "point": ["50 mm", 0, "5 mm"]}, "magnitude": "1 MPa"}]})
    done = subprocess.run([sys.executable, "-c", _APART, str(shop.ws.root), study_id], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    out = json.loads(done.stdout.splitlines()[-1])
    assert len(out["ids"]) == 1 and out["waiting"] == [] and out["problems"] == 0
    assert out["late"] == "needs_cad_shape" and out["loaded"] is False


def test_a_picture_of_the_result(shop, can_render):
    study_id = bar_study(shop, "For a picture")
    out, _ = run(shop.ws, study_id)
    shown = ask(shop.ws, "render.field", result_id=out["result_id"], field="displacement.magnitude", width=480, height=360)
    from pathlib import Path

    assert Path(shown.image.path).stat().st_size > 1000 and shown.image.mime_type == "image/png"


_SERVICE = """
import json, sys
from fea.core.workspace import Workspace
from fea.engine.scheduler import make_lanes
from fea.engine.service import EngineService, heavy_loaded

out = {}
with EngineService(Workspace(sys.argv[1]), lanes=make_lanes(1, 1, pin=False)) as engine:
    out["at_start"] = heavy_loaded()
    study_id, mesh_id = sys.argv[2], sys.argv[3]
    out["can_run"] = engine.call("study.check", {"study_id": study_id}).can_run
    out["images"] = len(engine.call("setup.render", {"study_id": study_id, "width": 480, "height": 360}).images)
    job = engine.submit("study.run", {"study_id": study_id, "mesh_id": mesh_id})
    done = engine.wait(job.id, timeout=240)
    out["run"] = [done.state, done.lane, sum(e.kind == "progress" for e in engine.events(done.id)), (done.error or {}).get("code")]
    out["listed"] = len(engine.call("study.get", {"study_id": study_id}).results)
    stopped = engine.submit("study.run", {"study_id": study_id, "mesh_id": mesh_id})
    engine.cancel(stopped.id)
    out["cancelled"] = engine.wait(stopped.id, timeout=120).state
    out["heavy"] = heavy_loaded()
    out["vtk"] = sorted(n for n in sys.modules if n.partition(".")[0] in ("vtk", "vtkmodules", "pyvista"))
print(json.dumps(out))
"""


@pytest.mark.slow
def test_the_path_through_the_engine_service_keeps_the_engine_process_light(shop, can_render, tmp_path):
    """The real service: short study commands and the set-up picture in the engine process, the run in a worker of a lane.
    No solver, mesher, CAD kernel or VTK may be loaded into the engine process by any of it."""
    import subprocess
    import sys

    from test_study_parts import own_copy

    own = own_copy(shop, tmp_path)
    study_id = bar_study(own, "Through the service")
    done = subprocess.run([sys.executable, "-c", _SERVICE, str(own.ws.root), study_id, own.mesh], capture_output=True, text=True, timeout=600,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert done.returncode == 0, done.stderr[-3000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["at_start"] == [] and out["heavy"] == [] and out["vtk"] == []
    assert out["can_run"] == "yes" and out["images"] >= 1 and out["listed"] == 1 and out["cancelled"] == "cancelled"
    state, lane, events, error = out["run"]
    assert state == "succeeded" and error is None and lane.startswith("cpu") and events >= 6  # 6,069 unknowns: a CPU lane
