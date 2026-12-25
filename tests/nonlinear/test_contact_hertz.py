"""A ball on a flat block (Hertz) through the study adapter, on the meshes of the case ``hertz_sphere_flat`` and against its closed form.

The meshes come from the recipe of the case, so the geometry engine and Gmsh are needed; without them, or without a card for the last
test, a test is skipped. The ball is held along the normal by the contact alone. Small deformation, as in the theory.
"""

from __future__ import annotations

import hertz_cases as hz
import numpy as np
import pytest

from fea.nonlinear import study as adapter
from fea.nonlinear.linsolve import gpu_usable
from fea.verify import analytic

#: Gates of the design: stress at the first point of contact and radius (medium mesh), force across the contact, reaction of the block.
STRESS_TOL, RADIUS_TOL, FORCE_TOL, REACTION_TOL = 0.01, 0.01, 1.0e-6, 1.0e-3
#: Answers of the card against those of the processor, over the largest value.
CARD_TOL = 1.0e-8


@pytest.fixture(scope="module")
def coarse(tmp_path_factory):
    return hz.hertz("coarse", tmp_path_factory.mktemp("coarse"))


@pytest.fixture(scope="module")
def medium(tmp_path_factory):
    return hz.hertz("medium", tmp_path_factory.mktemp("medium"))


def solved(case, monkeypatch, **options):
    """The result, and the contact set the run used (for its points)."""
    kept, original = [], adapter._problems

    def problems(*args):
        out = original(*args)
        kept.append(out[1].contact_set)
        return out

    monkeypatch.setattr(adapter, "_problems", problems)
    result = adapter.run_nonlinear_study(case.mesh, hz.in_house(case.study, **options), case.materials)
    return result, kept[-1]


def test_the_closed_form_is_that_of_the_product():
    form = analytic.hertz_sphere(hz.FORCE, hz.RADIUS, hz.YOUNG, hz.POISSON).values
    assert form["contact_radius"] == pytest.approx(hz.A, rel=1e-12) and form["peak_pressure"] == pytest.approx(hz.P0, rel=1e-12)


@pytest.mark.slow
def test_the_medium_mesh_against_the_closed_form(medium, monkeypatch):
    """Nothing but ``nl_contact_method`` is set."""
    result, contacts = solved(medium, monkeypatch)
    last = result.steps[-1]
    stress, radius = hz.centre_stress(medium, last), hz.radius_from_moment(contacts, last.node_fields["displacement"])
    row, = result.summary["contact"]["pairs"]
    force = abs(abs(row["force"][2]) / hz.QUARTER - 1.0)
    bottom = last.node_fields["reaction_force"][medium.mesh.face_nodes(medium.face["block_bottom"]), 2].sum()
    print(f"\nmedium: stress {({k: f'{100 * v:+.3f} %' for k, v in stress.items()})}, radius {100 * radius:+.3f} %, force {force:.1e}, bottom "
          f"{bottom / hz.QUARTER - 1.0:.1e}, {result.summary['increments']} increments, {result.provenance.timings['total']:.0f} s")
    assert max(map(abs, stress.values())) <= STRESS_TOL
    assert abs(radius) <= RADIUS_TOL
    assert force <= FORCE_TOL
    assert abs(bottom / hz.QUARTER - 1.0) <= REACTION_TOL
    assert result.summary["contact"]["held_by_contact"] == ["body 1: translation along z"]
    assert all(check.status in ("pass", "info") for check in result.checks), [(c.name, c.status) for c in result.checks]


@pytest.mark.gpu
def test_the_coarse_mesh_on_the_card_and_on_the_processor(coarse, monkeypatch):
    ok, why = gpu_usable()
    if not ok:
        pytest.skip(why)
    runs = {device: solved(coarse, monkeypatch, device=device, whole=True)[0] for device in ("gpu", "cpu")}
    assert runs["gpu"].summary["backend"] == "inhouse-gpu" and runs["cpu"].summary["backend"] == "inhouse-cpu"
    card, host = (runs[device].steps[-1] for device in ("gpu", "cpu"))
    off = {}
    for name in ("displacement", "stress", "contact_pressure"):
        a, b = card.node_fields[name], host.node_fields[name]
        assert np.array_equal(np.isnan(a), np.isnan(b))
        off[name] = float(np.nanmax(np.abs(a - b)) / np.nanmax(np.abs(b)))
    print(f"\ncard against processor: {({k: f'{v:.1e}' for k, v in off.items()})}")
    assert max(off.values()) <= CARD_TOL
    for result in runs.values():
        assert abs(abs(result.summary["contact"]["pairs"][0]["force"][2]) / hz.QUARTER - 1.0) <= FORCE_TOL
