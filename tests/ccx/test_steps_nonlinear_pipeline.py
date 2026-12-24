"""Nonlinear decks through the platform's own writer, runner and readers.

``fea.ccx.model.write_deck`` writes the model, ``NonlinearDeck.text`` (model-level cards followed by the
step block) is its step text, ``fea.ccx.runner.run_ccx`` runs it, ``fea.ccx.dat`` and ``fea.ccx.frd``
read the results back.
"""

from __future__ import annotations

import numpy as np
import pytest
import test_steps_nonlinear_helpers as h

from fea.ccx.steps_nonlinear import NonlinearControls, build_steps
from fea.core.materials import Material
from fea.core.study import (
    Amplitude,
    Contact,
    Displacement,
    Frictionless,
    NonlinearOptions,
    PressureLoad,
    TemperatureChange,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh

model = pytest.importorskip("fea.ccx.model")
runner = pytest.importorskip("fea.ccx.runner")
dat = pytest.importorskip("fea.ccx.dat")
frd = pytest.importorskip("fea.ccx.frd")

pytestmark = pytest.mark.ccx

E, NU, YIELD, HARDENING = 200e9, 0.3, 250e6, 20e9
EXPANSION = 12e-6  # 1/K
LENGTH, SIDE = 0.1, 0.01
TOL = 1e-4
X0, X1, Y0, Z0 = BOX_FACES["x0"], BOX_FACES["x1"], BOX_FACES["y0"], BOX_FACES["z0"]
SMALL = NonlinearOptions(large_deformation=False)


def solve(job_dir, mesh, study, materials, **options):
    """Write the deck with the model writer into ``job_dir``, run it, read the .dat and .frd files.

    ``job_dir`` is the test's own ``tmp_path``. A fixed folder is shared by every test run on the machine: two
    runs at once delete each other's files (seen once: "*ERROR in openfile: could not delete file job.dat").
    """
    deck = build_steps(study, mesh, materials, **options)
    info = model.write_deck(job_dir / "job.inp", mesh, study, materials, deck.text)
    run = runner.run_ccx(job_dir, "job", threads=h.CCX_THREADS, timeout=h.RUN_TIMEOUT_S, check=False)
    assert run.ok, run.errors
    return deck, info, run, dat.read_dat(run.outputs["dat"]), frd.read_frd(run.outputs["frd"])


def test_plastic_bar_through_the_model_writer_and_runner(tmp_path):
    material = Material(name="hardening", youngs_modulus=E, poisson_ratio=NU, density=7800.0,
                        plastic_curve=[(YIELD, 0.0), (YIELD + HARDENING * 0.5, 0.5)])
    mesh = box_mesh((LENGTH, SIDE, SIDE), (4, 1, 1))
    strain = 0.005
    study = h.make_study("nonlinear_static", {1: material}, nonlinear=SMALL,
                         supports=[Frictionless(faces=h.faces(X0, Y0, Z0)), Displacement(faces=h.faces(X1), ux=strain * LENGTH)])
    _, _, run, tables, results = solve(tmp_path, mesh, study, {1: material}, controls=NonlinearControls(ip_output=True))
    exact_stress = YIELD + E * HARDENING / (E + HARDENING) * (strain - YIELD / E)
    exact_plastic = (exact_stress - YIELD) / HARDENING
    assert run.increments == 6 and run.iterations == 12

    stress = tables.find("stresses", set_name=h.names.ALL_ELEMENTS)[-1]
    assert stress.column("sxx") == pytest.approx(exact_stress, rel=TOL)
    plastic = tables.find("equivalent plastic strain", set_name=h.names.ALL_ELEMENTS)
    if plastic:
        assert plastic[-1].values[:, 0] == pytest.approx(exact_plastic, rel=TOL)
    else:
        # fea.ccx.dat does not read this table yet: CalculiX prints its header as "...,pe)for set" without a space
        assert any("equivalent plastic strain" in warning for warning in tables.warnings)
        block = [b for b in h.read_dat(tmp_path / "job.dat") if b.title.startswith("equivalent plastic")][-1]
        assert h.ip_values(block)[:, 0] == pytest.approx(exact_plastic, rel=TOL)
    reaction = tables.find("total force", set_name=h.names.face_node_set(X0))[-1]
    assert -reaction.values[0, 0] == pytest.approx(exact_stress * SIDE * SIDE, rel=TOL)

    # the .frd file has one frame per increment, with the plastic strain extrapolated to the nodes
    assert len(results.find("DISP")) == run.increments
    nodal_plastic = results.find("PE")[-1].values[:, 0]
    assert nodal_plastic == pytest.approx(exact_plastic, rel=1e-3)
    assert results.find("DISP")[-1].values[:, 0].max() == pytest.approx(strain * LENGTH, rel=1e-6)


@pytest.mark.parametrize("plastic", [False, True], ids=["linear model: one step per frame", "plastic model: one step"])
def test_temperature_change_follows_its_amplitude(plastic, tmp_path):
    """CalculiX scales the temperature, not its change; the deck writer has to turn one into the other."""
    material = Material(name="steel", youngs_modulus=E, poisson_ratio=NU, density=7800.0, thermal_expansion=EXPANSION,
                        yield_strength=YIELD if plastic else None)
    mesh = box_mesh((LENGTH, SIDE, SIDE), (4, 1, 1))
    history = Amplitude(name="heat and cool", points=[(0.0, 0.0), (0.4, 1.0), (1.0, 0.5)])
    study = h.make_study(
        "quasi_static", {1: material}, supports=[Frictionless(faces=h.faces(X0, Y0, Z0))],
        loads=[TemperatureChange(delta=100.0, amplitude="heat and cool")], amplitudes=[history],
        transient=TransientOptions(duration=1.0, output_interval=0.2), nonlinear=SMALL,
    )
    deck, _, _, tables, results = solve(tmp_path, mesh, study, {1: material},
                                        controls=NonlinearControls(ip_output=True))
    assert deck.step_text.count("*STEP") == (1 if plastic else 5)
    strains = tables.find("strains", set_name=h.names.ALL_ELEMENTS)
    assert [t.time for t in strains] == pytest.approx([0.2, 0.4, 0.6, 0.8, 1.0])
    for table in strains:
        factor = np.interp(table.time, [0.0, 0.4, 1.0], [0.0, 1.0, 0.5])
        assert table.values[:, :3] == pytest.approx(EXPANSION * 100.0 * factor, rel=TOL)  # free expansion
    assert [block.value for block in results.find("DISP")] == pytest.approx([0.2, 0.4, 0.6, 0.8, 1.0])


def test_temperature_change_without_amplitude_ramps_in_a_linear_event(tmp_path):
    material = Material(name="steel", youngs_modulus=E, poisson_ratio=NU, density=7800.0, thermal_expansion=EXPANSION)
    mesh = box_mesh((LENGTH, SIDE, SIDE), (4, 1, 1))
    study = h.make_study("quasi_static", {1: material}, supports=[Frictionless(faces=h.faces(X0, Y0, Z0))],
                         loads=[TemperatureChange(delta=-50.0)], transient=TransientOptions(duration=2.0, output_interval=0.5),
                         nonlinear=SMALL)
    _, _, _, tables, _ = solve(tmp_path, mesh, study, {1: material}, controls=NonlinearControls(ip_output=True))
    strains = tables.find("strains", set_name=h.names.ALL_ELEMENTS)
    assert len(strains) == 4
    for table in strains:
        assert table.values[:, 0] == pytest.approx(-EXPANSION * 50.0 * table.time / 2.0, rel=TOL)


def test_contact_cards_land_before_the_first_step_of_a_written_deck(tmp_path):
    material = Material(name="steel", youngs_modulus=E, poisson_ratio=NU, density=7800.0)
    mesh = h.two_blocks()
    pressure = 100e6
    study = h.make_study(
        "nonlinear_static", {1: material, 2: material}, nonlinear=SMALL,
        supports=[Frictionless(faces=h.faces(1, 7, 3, 9, 5))], loads=[PressureLoad(faces=h.faces(12), magnitude=pressure)],
        contacts=[Contact(kind="frictionless", faces_a=h.faces(6), faces_b=h.faces(11))],
    )
    deck, info, run, tables, results = solve(tmp_path, mesh, study, {1: material, 2: material},
                                             controls=NonlinearControls(ip_output=True))
    text = (tmp_path / "job.inp").read_text()
    assert text.index("*SOLID SECTION") < text.index("*CONTACT PAIR") < text.index("*STEP")
    stress = tables.find("stresses", set_name=h.names.ALL_ELEMENTS)[-1]
    assert stress.column("szz") == pytest.approx(-pressure, rel=TOL)
    # the contact results reach the .frd file
    assert any(block.name.startswith("CONTACT") for block in results.blocks)
    assert run.increments >= 1 and info.path.endswith("job.inp")
