"""Card text of ``fea.ccx.bc`` and ``fea.ccx.steps_linear`` without running CalculiX."""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

from fea.ccx import bc
from fea.ccx.bc import Cards, fmt, load_cards, support_cards, thermal_cards
from fea.ccx.steps_linear import build_steps
from fea.core.errors import InputError, MeshError, NotSupportedError
from fea.core.geometry import BodiesById, FacesById, FacesByName
from fea.core.materials import get_material
from fea.core.study import (
    Contact,
    Convection,
    Displacement,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Frictionless,
    Gravity,
    HeatFlow,
    HeatFluxLoad,
    InternalHeat,
    MaterialAssignment,
    PressureLoad,
    Radiation,
    StudySpec,
    TemperatureChange,
)
from fea.core.testing import BOX_FACES, box_mesh

STEEL = get_material("steel")


def faces(*keys: str) -> FacesById:
    return FacesById(ids=[BOX_FACES[k] for k in keys])


def study(type_: str, **kw) -> StudySpec:
    return StudySpec(name="t", type=type_, materials=[MaterialAssignment(material="steel")], **kw)


def rotated_box(divisions=(2, 1, 1)):
    mesh = box_mesh((2.0, 0.5, 0.4), divisions)
    a, b = 0.6, -0.9
    rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    R = rz @ ry
    mesh.nodes = mesh.nodes @ R.T
    return mesh, R


# ------------------------------------------------------------------------------------- numbers
@pytest.mark.parametrize("x", [0.0, 1.0, -3.5, 1 / 3, -1.2345678901234567e-05, 6.02214076e23, -2.0e-300, 210e9, 12e-6])
def test_fmt_fits_twenty_characters_and_round_trips_closely(x):
    text = fmt(x)
    assert len(text) <= bc.MAX_FIELD_CHARS
    assert float(text) == pytest.approx(x, rel=1e-13, abs=0.0)


def test_fmt_keeps_short_numbers_exact():
    assert fmt(0.1) == "0.1" and fmt(293.15) == "293.15" and fmt(-1e6) == "-1000000.0"


def test_fmt_rejects_non_finite():
    with pytest.raises(InputError):
        fmt(float("nan"))


# ---------------------------------------------------------------------------------- integrals
def test_area_volume_and_force_quadrature_on_a_box():
    mesh = box_mesh((2.0, 0.5, 0.4), (3, 2, 2))
    assert bc.face_area(mesh, [BOX_FACES["x1"]]) == pytest.approx(0.2, rel=1e-14)
    assert bc.face_area(mesh, [BOX_FACES["x0"], BOX_FACES["y0"]]) == pytest.approx(0.2 + 0.8, rel=1e-14)
    assert bc.body_volume(mesh, [1]) == pytest.approx(0.4, rel=1e-14)
    F = np.array([3.0, -4.0, 12.0])
    f = bc.nodal_forces(mesh, [BOX_FACES["x1"]], F)
    np.testing.assert_allclose(f.sum(axis=0), F, rtol=1e-14)
    corners = np.unique(mesh.tris[mesh.face_tris([BOX_FACES["x1"]])][:, :3])
    assert np.abs(f[corners]).max() < 1e-14 * np.abs(F).max()  # flat TRI6 corners carry no uniform traction


def test_force_matches_the_in_house_load_vector():
    loads = pytest.importorskip("fea.fem.loads")
    mesh, _ = rotated_box((3, 2, 2))
    F = (10.0, -20.0, 5.0)
    mine = bc.nodal_forces(mesh, [BOX_FACES["x1"], BOX_FACES["y1"]], F).ravel()
    theirs = loads.force_vector(mesh, [BOX_FACES["x1"], BOX_FACES["y1"]], F)
    np.testing.assert_allclose(mine, theirs, rtol=0, atol=1e-13 * np.abs(theirs).max())


def test_curved_face_area_converges():
    """A cylinder-like face: curve the mid-side nodes of the y1 face and compare with the exact arc length."""
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 4, 1))
    x = mesh.nodes
    r = 2.0  # y = 1 + (r - sqrt(r^2 - (x - 0.5)^2)) bulges the y1 face outward along x
    on = np.isclose(x[:, 1], 1.0)
    x[on, 1] = 1.0 + r - np.sqrt(r * r - (x[on, 0] - 0.5) ** 2)
    arc = 2 * r * math.asin(0.5 / r)  # exact arc length over x in [0, 1]
    area = bc.face_area(mesh, [BOX_FACES["y1"]])
    assert area == pytest.approx(arc * 1.0, rel=2e-4)


# ---------------------------------------------------------------------------------- supports
def test_fixed_displacement_and_axis_frictionless_cards():
    mesh = box_mesh((1, 1, 1), (1, 1, 1))
    cards = support_cards(
        [Fixed(faces=faces("x0")), Displacement(faces=faces("x1"), ux=1e-3, uz=0.0, amplitude=None),
         Frictionless(faces=faces("y0", "z1"))],
        mesh,
    )
    assert cards.model == ""
    assert "*BOUNDARY\nNF1, 1, 3\n" in cards.step
    assert "NF2, 1, 1, 0.001\n" in cards.step and "NF2, 3, 3\n" in cards.step
    assert "NF3, 2, 2\n" in cards.step and "NF6, 3, 3\n" in cards.step


def test_displacement_amplitude_and_homogeneous_forms():
    mesh = box_mesh((1, 1, 1), (1, 1, 1))
    sup = [Displacement(faces=faces("x1"), uy=2e-3, amplitude="ramp")]
    assert "*BOUNDARY, AMPLITUDE=ramp\nNF2, 2, 2, 0.002\n" in support_cards(sup, mesh, amplitudes=True).step
    assert "AMPLITUDE" not in support_cards(sup, mesh).step
    assert "*BOUNDARY\nNF2, 2, 2\n" in support_cards(sup, mesh, amplitudes=True, homogeneous=True).step


def _equations(model: str) -> list[tuple[int, list[tuple[int, int, float]]]]:
    lines = model.splitlines()
    assert lines[0] == "*EQUATION"
    out, i = [], 1
    while i < len(lines):
        n = int(lines[i])
        vals = [v.strip() for v in lines[i + 1].split(",")]
        out.append((n, [(int(vals[3 * k]), int(vals[3 * k + 1]), float(vals[3 * k + 2])) for k in range(n)]))
        i += 2
    return out


def test_oblique_frictionless_writes_one_equation_per_normal():
    mesh, R = rotated_box()
    cards = support_cards([Frictionless(faces=faces("x0", "y0", "z0"))], mesh)
    eqs = _equations(cards.model)
    spc = re.findall(r"^(\d+), (\d), \d$", cards.step, re.M)
    normals = {"x0": -R[:, 0], "y0": -R[:, 1], "z0": -R[:, 2]}
    on = {k: set((mesh.face_nodes([BOX_FACES[k]]) + 1).tolist()) for k in normals}
    dependent: set[tuple[int, int]] = set()
    rows_per_node: dict[int, list[np.ndarray]] = {}
    for _n, terms in eqs:
        node = terms[0][0]
        assert all(t[0] == node for t in terms) and terms[0][2] == 1.0
        assert (node, terms[0][1]) not in dependent  # a dof is dependent at most once
        dependent.add((node, terms[0][1]))
        row = np.zeros(3)
        for _, dof, c in terms:
            row[dof - 1] = c
        rows_per_node.setdefault(node, []).append(row)
    for node, dof in spc:  # single-term rows after the reduction are written as SPCs
        row = np.zeros(3)
        row[int(dof) - 1] = 1.0
        rows_per_node.setdefault(int(node), []).append(row)
    for node, rows in rows_per_node.items():
        expected = [normals[k] for k in normals if node in on[k]]
        assert len(rows) == len(expected)
        # each equation lies in the span of the node's normals and the rows have full rank
        basis = np.array(expected)
        for row in rows:
            coef, *_ = np.linalg.lstsq(basis.T, row, rcond=None)
            np.testing.assert_allclose(basis.T @ coef, row, atol=1e-12)
        assert np.linalg.matrix_rank(np.array(rows)) == len(expected)
    corner = on["x0"] & on["y0"] & on["z0"]
    assert len(corner) == 1
    assert {int(d) for n, d in spc if int(n) in corner} == {1, 2, 3}  # three normals fix the corner
    assert all(terms[0][0] not in corner for _, terms in eqs)


def test_oblique_frictionless_next_to_a_fixed_face_avoids_constrained_dofs():
    mesh, _ = rotated_box()
    cards = support_cards([Frictionless(faces=faces("y0")), Fixed(faces=faces("x0"))], mesh)
    fixed = set((mesh.face_nodes([BOX_FACES["x0"]]) + 1).tolist())
    for _, terms in _equations(cards.model):
        assert terms[0][0] not in fixed  # nodes on the fixed face need no equation at all


def test_oblique_frictionless_with_nonzero_displacement_is_refused():
    mesh, _ = rotated_box()
    with pytest.raises(NotSupportedError) as raised:
        support_cards([Frictionless(faces=faces("y0")), Displacement(faces=faces("x0"), ux=1e-3)], mesh)
    assert raised.value.code == "ccx_oblique_displacement" and raised.value.hint


def test_unresolved_selector_is_refused():
    mesh = box_mesh()
    with pytest.raises(InputError):
        support_cards([Fixed(faces=FacesByName(names=["top"]))], mesh)


def test_unknown_face_is_refused():
    mesh = box_mesh()
    with pytest.raises(MeshError):
        load_cards(ForceLoad(faces=FacesById(ids=[42]), vector=(1.0, 0.0, 0.0)), mesh)


# -------------------------------------------------------------------------------------- loads
def test_load_cards():
    mesh = box_mesh((1, 1, 1), (2, 2, 2))
    p = load_cards(PressureLoad(faces=faces("z1"), magnitude=5e5), mesh, amplitude="a1")
    assert p.step == "*DSLOAD, AMPLITUDE=a1\nSF6, P, 500000.0\n"
    g = load_cards(Gravity(acceleration=(0.0, 0.0, -9.80665)), mesh)
    assert g.step == "*DLOAD\nEALL, GRAV, 9.80665, 0.0, 0.0, -1.0\n"
    t = load_cards(TemperatureChange(delta=50.0), mesh, reference_temperature=300.0)
    assert t.model == "*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 300.0\n"
    assert t.step == "*TEMPERATURE\nNALL, 350.0\n"
    f = load_cards(ForceLoad(faces=faces("x1"), vector=(0.0, 0.0, 8.0)), mesh)
    lines = f.step.splitlines()
    assert lines[0] == "*CLOAD"
    assert all(line.split(",")[1].strip() == "3" for line in lines[1:])
    assert sum(float(line.split(",")[2]) for line in lines[1:]) == pytest.approx(8.0, rel=1e-14)


def test_temperature_change_on_some_bodies_lists_their_nodes():
    mesh = box_mesh((2, 1, 1), (2, 1, 1))
    centroid = mesh.nodes[mesh.tets[:, :4]].mean(axis=1)
    mesh.tet_body[centroid[:, 0] > 1.0] = 2
    t = load_cards(TemperatureChange(bodies=BodiesById(ids=[2]), delta=10.0), mesh, reference_temperature=0.0)
    nodes = {int(line.split(",")[0]) for line in t.step.splitlines()[1:]}
    assert nodes == set((np.unique(mesh.tets[mesh.tet_body == 2]) + 1).tolist())


# ------------------------------------------------------------------------------------ thermal
def test_thermal_cards():
    mesh = box_mesh((2.0, 0.5, 0.4), (2, 1, 1))
    assert thermal_cards(FixedTemperature(faces=faces("x0"), temperature=310.0), mesh).step == "*BOUNDARY\nNF1, 11, 11, 310.0\n"
    assert thermal_cards(HeatFluxLoad(faces=faces("x0"), flux=1e3), mesh).step == "*DFLUX\nSF1, S, 1000.0\n"
    hf = thermal_cards(HeatFlow(faces=faces("x1"), power=40.0), mesh).step.splitlines()
    assert hf[0] == "*DFLUX" and hf[1].startswith("SF2, S, ")
    assert float(hf[1].split(",")[2]) == pytest.approx(200.0, rel=1e-14)  # 40 W over 0.2 m^2
    ih = thermal_cards(InternalHeat(power=80.0), mesh).step.splitlines()
    assert ih[0] == "*DFLUX" and ih[1].startswith("EB1, BF, ")
    assert float(ih[1].split(",")[2]) == pytest.approx(200.0, rel=1e-14)  # 80 W over 0.4 m^3
    film = thermal_cards(Convection(faces=faces("x1"), coefficient=10.0, ambient_temperature=290.0), mesh).step
    n_tris = len(mesh.face_tris([BOX_FACES["x1"]]))
    assert film.startswith("*FILM\n") and len(film.splitlines()) == 1 + n_tris
    assert all(re.fullmatch(r"\d+, F[1-4], 290.0, 10.0", line) for line in film.splitlines()[1:])
    rad = thermal_cards(Radiation(faces=faces("x1"), emissivity=0.5, ambient_temperature=300.0), mesh)
    assert rad.model.startswith("*PHYSICAL CONSTANTS, ABSOLUTE ZERO=0., STEFAN BOLTZMANN=5.670374419e-08")
    assert all(re.fullmatch(r"\d+, R[1-4], 300.0, 0.5", line) for line in rad.step.splitlines()[1:])


def test_film_lines_name_the_true_element_faces():
    mesh = box_mesh((1, 1, 1), (2, 2, 2))
    film = thermal_cards(Convection(faces=faces("z0"), coefficient=1.0, ambient_temperature=0.0), mesh).step
    pairs = {(int(a), int(b[1:])) for a, b, *_ in (line.split(", ") for line in film.splitlines()[1:])}
    idx = mesh.face_tris([BOX_FACES["z0"]])
    assert pairs == set(zip((mesh.tri_tet[idx] + 1).tolist(), (mesh.tri_local[idx] + 1).tolist(), strict=True))


def test_cards_join():
    joined = Cards.join([Cards("a\n", "b\n"), Cards(step="c\n"), Cards(model="d\n")])
    assert joined == Cards("a\nd\n", "b\nc\n")


# ---------------------------------------------------------------------------------- the steps
def test_build_steps_static_text():
    mesh = box_mesh((1, 1, 1), (1, 1, 1))
    spec = study("static", supports=[Fixed(faces=faces("x0"))], loads=[PressureLoad(faces=faces("x1"), magnitude=1.0)])
    text = build_steps(spec, mesh, {1: STEEL})
    assert text.startswith("*STEP\n*STATIC\n") and text.endswith("*END STEP\n")
    assert "*NODE FILE\nU, RF\n*EL FILE\nS, E\n" in text
    assert "*NODE PRINT, NSET=NF1, TOTALS=ONLY\nRF\n" in text
    assert "*EL PRINT, ELSET=EALL, TOTALS=ONLY\nELSE, EVOL, EMAS\n" in text


def test_build_steps_modal_buckling_thermal_text():
    mesh = box_mesh((1, 1, 1), (1, 1, 1))
    sup = [Fixed(faces=faces("x0"))]
    modal = build_steps(study("modal", supports=sup, modal={"n_modes": 5, "max_frequency": 300.0}), mesh, {1: STEEL})
    assert "*FREQUENCY\n5, 0.0, 300.0\n" in modal and "*NODE FILE\nU\n" in modal
    buck = build_steps(study("buckling", supports=sup, loads=[ForceLoad(faces=faces("x1"), vector=(-1.0, 0.0, 0.0))],
                             buckling={"n_modes": 2}), mesh, {1: STEEL})
    assert buck.count("*STEP") == 1 and "*BUCKLE\n2, 1e-06\n" in buck and "*NODE FILE\nU, RF\n" in buck
    th = [FixedTemperature(faces=faces("x0"), temperature=300.0), HeatFluxLoad(faces=faces("x1"), flux=10.0)]
    heat = build_steps(study("thermal", thermal=th, thermal_options={"initial_temperature": 280.0}), mesh, {1: STEEL})
    assert heat.startswith("*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 280.0\n*STEP\n*HEAT TRANSFER, STEADY STATE\n")
    assert "*NODE PRINT, NSET=NF1, TOTALS=ONLY\nRFL\n" in heat
    ts = build_steps(study("thermal_stress", thermal=th, supports=sup, reference_temperature=293.15), mesh, {1: STEEL})
    assert ts.startswith("*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 293.15\n")
    assert ts.index("*HEAT TRANSFER") < ts.index("*STATIC")
    assert "TOTALS=ONLY\nEVOL, EMAS\n" in ts  # no ELSE: energy output after a heat step is refused by CalculiX


@pytest.mark.parametrize("type_", ["nonlinear_static", "dynamic", "quasi_static", "electronics_cooling"])
def test_other_types_are_not_mine(type_):
    extra = {"transient": {"duration": 1.0}} if type_ in ("dynamic", "quasi_static") else {}
    with pytest.raises(NotSupportedError):
        build_steps(study(type_, **extra), box_mesh(), {1: STEEL})


def test_refusals():
    mesh = box_mesh()
    mats = {1: STEEL}
    with pytest.raises(NotSupportedError):  # contacts belong to the nonlinear writer
        build_steps(study("static", contacts=[Contact(faces_a=faces("x0"), faces_b=faces("x1"))]), mesh, mats)
    with pytest.raises(NotSupportedError):  # transient heat belongs to the transient writer
        build_steps(study("thermal", thermal=[FixedTemperature(faces=faces("x0"), temperature=1.0)],
                          thermal_options={"transient": True}), mesh, mats)
    with pytest.raises(InputError):  # nothing fixes the temperature level
        build_steps(study("thermal", thermal=[HeatFluxLoad(faces=faces("x0"), flux=1.0)]), mesh, mats)
    no_k = STEEL.model_copy(update={"conductivity": None})
    with pytest.raises(InputError):
        build_steps(study("thermal", thermal=[FixedTemperature(faces=faces("x0"), temperature=1.0)]), mesh, {1: no_k})
    with pytest.raises(NotSupportedError):
        build_steps(study("buckling", supports=[Fixed(faces=faces("x0"))], loads=[TemperatureChange(delta=1.0)]), mesh, mats)
    with pytest.raises(InputError):
        build_steps(study("buckling", supports=[Fixed(faces=faces("x0"))]), mesh, mats)
    with pytest.raises(InputError):  # a static solve without supports is singular
        build_steps(study("static", loads=[Gravity()]), mesh, mats)
