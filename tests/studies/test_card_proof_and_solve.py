"""The proof that a study has no stress, the check of the solve, and the band beside a curved surface: what a review found missing.

Every case has an answer known without the solver under test: zero, a stress worked out by hand, the part at rest, or Lame's tube.
"""

import dataclasses

import numpy as np
import pytest
from test_card_measured_gates import F, check, study
from test_card_solver_error import (
    DIRECT,
    FLAT,
    ITERATIVE,
    SOLVERS,
    block_and_cube,
    heated,
    lame,
    moved,
    pressed_tube,
    solved,
    stretched_z,
    tube,
)
from test_card_zero_stress import BOX, SLIDING, SPOT, STEEL, card, of_two, ring, soft, with_patch

from fea.core.geometry import BodiesById, FacesById
from fea.core.mesh import Mesh
from fea.core.study import (
    Amplitude,
    Contact,
    Convection,
    Displacement,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Frictionless,
    Gravity,
    InternalHeat,
    MomentLoad,
    PressureLoad,
    SolverOptions,
    StudySpec,
    TemperatureFromResult,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit.extras import EXTRA_OPTIONS
from fea.results.derive import von_mises
from fea.studies import bonds
from fea.studies import evidence as ev
from fea.studies.bonds import BOND_HELD, bond_checks, nearest_on, tie_states
from fea.studies.evidence import _missed_traction, collect_evidence, peak_stress_evidence
from fea.studies.extras import ACTING_KEYS, TOUCHING_KEYS, acts_from_extra, can_touch
from fea.studies.gates import percent_text, stress_peak_gate
from fea.studies.run import run_study
from fea.studies.stress_error import BONDS_TIED, CHANGE_RANGE, free_of_stress, heat_stress, share_nodes

HOT = STEEL.model_copy(update={"conductivity": 50.0})
BACKENDS = ["inhouse", pytest.param("ccx", marks=pytest.mark.ccx)]


def run(mesh, spec, materials, backend, **more):
    """The largest von Mises stress, whether the study shows it to be zero, and the stress check of the card."""
    spec = of_two(spec, materials).model_copy(update={"solver": SolverOptions(backend=backend, **(DIRECT if backend == "inhouse" else {}))})
    result = run_study(mesh, spec, materials, backend=backend, **more)
    step = result.steps[-1]
    return float(von_mises(step.node_fields["stress"]).max()), free_of_stress(mesh, spec, materials, step), check(result.confidence, "stress_peak")


def side_by_side(a: Mesh, b: Mesh) -> Mesh:
    """Two parts, body 1 with faces 1 to 6 and body 2 with faces 7 to 12."""
    return Mesh(nodes=np.vstack([a.nodes, b.nodes]), tets=np.vstack([a.tets, b.tets + a.n_nodes]).astype(a.tets.dtype),
                tet_body=np.r_[a.tet_body, b.tet_body + 1].astype(a.tet_body.dtype), tris=np.vstack([a.tris, b.tris + a.n_nodes]).astype(a.tris.dtype),
                tri_face=np.r_[a.tri_face, b.tri_face + 6].astype(a.tri_face.dtype), tri_tet=np.r_[a.tri_tet, b.tri_tet + a.n_tets].astype(a.tri_tet.dtype),
                tri_local=np.r_[a.tri_local, b.tri_local])


def bonded_and_heated(*both) -> StudySpec:
    """Both parts slide on the planes ``both`` and body 1 on x0 if it is not among them; x1 of body 1 is bonded to x0 of body 2; 50 K."""
    ids = [BOX_FACES[n] + shift for n in both for shift in (0, 6)] + ([] if "y1" in both else [BOX_FACES["x0"]])
    return study("nonlinear_static", supports=[Frictionless(faces=FacesById(ids=ids))], loads=[heated((1, 2))],
                 contacts=[Contact(kind="bonded", faces_a=F("x1"), faces_b=FacesById(ids=[BOX_FACES["x0"] + 6]))])


# ----------------------------------------------------------------------------- the proof: bonds
@pytest.mark.ccx
@pytest.mark.parametrize(("gap", "least"), [(0.0, 0.0), (1e-6, 3e6), (1e-5, 3e7)])
def test_a_bond_that_closes_a_gap_is_a_stress(gap, least):
    """Quarter rings, 30 to 50 mm and from 50 mm plus the gap to 70 mm. CalculiX first ties the nodes, which moves them and strains nothing; its
    result then does not fit the mesh, and ``fea.ccx.solve`` runs the study again with the bond as tied contact. That one starts with the gap as an
    overlap and pulls it shut: 3.3 MPa for 1 micrometre, ten times that for ten. The card called all three zero."""
    mesh = side_by_side(tube(0.05, 0.02, 0.02, (2, 4, 1)), tube(0.07, 0.02 - gap, 0.02, (2, 4, 1)))
    peak, free, told = run(mesh, bonded_and_heated("y0", "y1", "z0"), {1: STEEL, 2: STEEL}, "ccx")
    assert free == (gap == 0.0) and (told.status == "info") == (gap == 0.0)
    assert peak < 1.0 if gap == 0.0 else least < peak < 1.3 * least


@pytest.mark.ccx
def test_flat_bonded_faces_need_no_matching_nodes():
    mesh = side_by_side(box_mesh((0.05,) * 3, (3, 3, 3)), box_mesh((0.05,) * 3, (4, 4, 4), origin=(0.05, 0.0, 0.0)))
    peak, free, told = run(mesh, bonded_and_heated("y0", "z0"), {1: STEEL, 2: STEEL}, "ccx")
    assert free and peak < 1.0 and told.status == "info"


def blocks(a, b, size_a=(0.05,) * 3, size_b=(0.05,) * 3, at=(0.0, 0.0), gap=0.0) -> Mesh:
    """Two blocks along x, the second behind the first, moved by ``at`` across."""
    return side_by_side(box_mesh(size_a, a), box_mesh(size_b, b, origin=(size_a[0] + gap, *at)))


def sleeve(a, b, gap=0.0) -> Mesh:
    return side_by_side(tube(0.05, 0.02, 0.02, a), tube(0.07, 0.02 - gap, 0.02, b))


def tied(faces, dependent, supports=()) -> StudySpec:
    """Two parts of one material, bonded (the side ``dependent`` is moved) and 50 K warmer, sliding on the faces ``faces``."""
    return study("nonlinear_static", supports=[Frictionless(faces=FacesById(ids=list(faces))), *supports], loads=[heated((1, 2))],
                 contacts=[Contact(kind="bonded", faces_a=F("x1"), faces_b=FacesById(ids=[7]))], extra={"ccx_contact_dependent": dependent})


def run_tied(mesh, spec, materials=None):
    """As ``run``, with the settings of the bond kept, and the step."""
    materials = materials or {1: STEEL, 2: STEEL}
    spec = of_two(spec, materials).model_copy(update={"solver": SolverOptions(backend="ccx", extra=spec.solver.extra)})
    result = run_study(mesh, spec, materials, backend="ccx")
    step = result.steps[-1]
    return float(von_mises(step.node_fields["stress"]).max()), free_of_stress(mesh, spec, materials, step), result.confidence, (mesh, spec, materials, step)


CUTS, SIDES = (3, 4, 5, 9, 10, 11), (1, 3, 5, 9, 11)


@pytest.mark.ccx
@pytest.mark.parametrize("dependent", ["a", "b"])
@pytest.mark.parametrize(("mesh", "faces", "flat"), [
    (blocks((2, 6, 6), (3, 2, 2), (0.02, 0.1, 0.1), (0.05, 0.03, 0.03), (0.03, 0.03)), (1, 3, 5), "b"),
    (blocks((2, 5, 4), (2, 4, 3), (0.01, 0.06, 0.04), (0.01, 0.06, 0.04), (0.03, 0.0)), (1, 3, 5, 11), ""),
    (blocks((2, 6, 6), (2, 3, 3), (0.01, 0.2, 0.2)), SIDES, "b"),
    (sleeve((2, 4, 1), (2, 3, 1)), CUTS, ""),
    (sleeve((2, 4, 2), (2, 8, 3)), CUTS, ""),
    (blocks((3, 3, 3), (4, 4, 4), gap=3e-7), SIDES, ""),
], ids=["boss", "lap joint", "wide plate", "sleeve", "sleeve on a finer one", "gap of 0.3 micrometres"])
def test_a_tie_strains_nothing_whatever_the_meshes(mesh, faces, flat, dependent):
    """One material, heated evenly: 1e-6 Pa. The card failed it or spoke of a singularity where a tied node was not on the other face. ``flat``: the
    side whose nodes all lie on a flat part of the other one."""
    peak, free, told, asked = run_tied(mesh, tied(faces, dependent))
    assert peak < 1e-3 and free and check(told, "stress_peak").status == "info"
    del asked[3].meta[BONDS_TIED]  # without the word of the run it is taken as tied contact, which does strain some of these
    assert free_of_stress(*asked) == (dependent == flat)


@pytest.mark.ccx
def test_a_tie_that_moves_a_supported_node_can_strain_the_part():
    """Block 2 is held at both ends in the way it grows, but the tie moves its near end by 0.3 micrometres first, and that much of its growth is
    missing: E alpha dT gap / length = 2.1e11 * 6e-4 * 3e-7 / 0.05 = 756 Pa."""
    gap, grows = 3e-7, 1.2e-5 * 50.0
    mesh = blocks((3, 3, 3), (4, 4, 4), gap=gap)
    ends = [Displacement(faces=FacesById(ids=[face]), ux=grows * x) for face, x in ((7, 0.05 + gap), (8, 0.1 + gap))]
    peak, free, told, _ = run_tied(mesh, tied((3, 5, 9, 11), "b", ends))
    assert 700.0 < peak < 1000.0 and not free and check(told, "stress_peak").status != "info"


@pytest.mark.ccx
def test_a_real_stress_of_a_tie_is_not_zero():
    mesh = sleeve((2, 4, 1), (2, 6, 1))
    other = STEEL.model_copy(update={"thermal_expansion": 2.4e-5})
    one = tied(CUTS, "a").model_copy(update={"loads": [heated((1,))]})
    for spec, materials in ((tied(CUTS, "a"), {1: STEEL, 2: other}), (one, None)):
        peak, free, told, _ = run_tied(mesh, spec, materials)
        assert peak > 1e8 and not free and check(told, "stress_peak").status != "info"


@pytest.mark.ccx
def test_what_rounding_leaves_where_nothing_is_shown_is_a_warning():
    """The study asks for 0.18 nm less than block 2 grows, so it does not show a zero; the tie moves the node by just that much, and 6e-5 Pa are
    left. The card failed it."""
    ends = [Displacement(faces=FacesById(ids=[face]), ux=1.2e-5 * 50.0 * x) for face, x in ((7, 0.05), (8, 0.1 + 3e-7))]
    peak, free, told, _ = run_tied(blocks((3, 3, 3), (4, 4, 4), gap=3e-7), tied((3, 5, 9, 11), "b", ends))
    said = check(told, "stress_peak")
    assert peak < 1e-2 and not free
    assert said.status == "warn" and said.value is None and "cannot be told from zero" in said.message and "singularity" not in said.message
    assert said.details["heat_stress"] == pytest.approx(2.1e11 * 1.2e-5 * 50.0)
    assert told.error_band["stress"] is None and told.error_band["displacement"] is None


def graded(edges, size=(0.05, 0.04)) -> Mesh:
    """One cell thick in x and z, with cells along y that end at ``edges`` (m)."""
    mesh = box_mesh((size[0], 1.0, size[1]), (1, len(edges) - 1, 1))
    x = mesh.nodes.copy()
    x[:, 1] = np.interp(x[:, 1], np.linspace(0.0, 1.0, len(edges)), edges)
    return dataclasses.replace(mesh, nodes=x)


REFINED = graded(np.r_[np.arange(21) * 5e-4, 0.05])  # 20 cells of 0.5 mm beside one of 40 mm


@pytest.mark.ccx
@pytest.mark.parametrize(("at", "gap", "length"), [(0.0, 4e-7, 0.05), (1.0, 1e-5, 0.02)], ids=["at the origin", "1 m from it"])
def test_a_tied_node_on_a_large_triangle_beside_a_refined_patch_is_not_lost(at, gap, length):
    """A slab 1 mm wide, 0.2 mm beside the refined patch, held at both ends by what fits it before the tie moves its near end: E alpha dT gap / length =
    1.0 and 63 kPa. The search looked at the 16 triangles with the nearest centres, all of them in the patch, and the card called both zero."""
    grows = 1.2e-5 * 50.0
    mesh = side_by_side(REFINED, box_mesh((length, 1e-3, 0.02), (2, 1, 6), origin=(0.05 + gap, 0.0102, 0.01)))
    mesh = dataclasses.replace(mesh, nodes=mesh.nodes + np.array([at, 0.0, 0.0]))
    held = [Displacement(faces=FacesById(ids=[1]), ux=grows * at), Displacement(faces=FacesById(ids=[9]), uy=grows * 0.0102), Displacement(faces=FacesById(ids=[11]), uz=grows * 0.01),
            *(Displacement(faces=FacesById(ids=[face]), ux=grows * (at + 0.05 + gap + x)) for face, x in ((7, 0.0), (8, length)))]
    spec = tied((3, 5), "b", held)
    peak, free, told, asked = run_tied(mesh, spec.model_copy(update={"solver": SolverOptions()}))  # the default choice of the side that is moved
    by_hand = 2.1e11 * grows * gap / length
    assert 0.9 * by_hand < peak < 1.4 * by_hand and asked[3].meta[BONDS_TIED]
    assert not free and check(told, "stress_peak").status != "info" and check(told, BOND_HELD) is None


def test_the_nearest_point_is_found_by_distance_and_what_is_not_found_is_shown():
    face = REFINED.nodes[REFINED.tris[REFINED.face_tris([2])]]
    x = np.array([[0.05 + 3e-7, y, z] for y in (0.0102, 0.0107, 0.03) for z in (0.01, 0.02, 0.03)] + [[0.05, -1e-5, 0.02], [0.0503, 0.02, 0.02]])
    near = nearest_on(x, face, 1e-6)
    assert near.off[:9] == pytest.approx(3e-7, rel=1e-6) and (near.tri[:9] >= 0).all() and not near.none[:9].any()
    assert near.none[9:].all() and np.isinf(near.off[9:]).all()  # beyond the edge, and across a gap
    # a curved face with fine and coarse cells, from both sides of it: found where it is within reach, and shown not to be where it is not
    bent = box_mesh((1.0, 1.0, 0.02), (1, 24, 2))
    r, y, z = bent.nodes.T
    a = 0.5 * np.pi * np.interp(y, np.linspace(0.0, 1.0, 25), np.r_[np.linspace(0.0, 0.1, 23), 0.55, 1.0])
    bent = dataclasses.replace(bent, nodes=np.column_stack([(0.03 + 0.02 * r) * np.cos(a), (0.03 + 0.02 * r) * np.sin(a), z]))
    face = bent.nodes[bent.tris[bent.face_tris([2])]]
    rng = np.random.default_rng(1)
    w = rng.dirichlet(np.ones(3), 500)
    on = np.einsum("na,nai->ni", np.column_stack([w * (2 * w - 1), 4 * w * w[:, [1, 2, 0]]]), face[rng.integers(0, len(face), 500)])
    way = on * [1.0, 1.0, 0.0] / np.linalg.norm(on[:, :2], axis=1)[:, None]
    for off, found in ((0.0, True), (5e-7, True), (-5e-7, True), (3e-6, False), (-3e-6, False), (1e-3, False)):
        near = nearest_on(on + off * way, face, 1e-6)
        assert ((near.tri >= 0) == found).all() and (near.none != found).all()
        assert not found or (near.off <= abs(off) + 1e-14).all()


@pytest.mark.ccx
def test_a_tied_node_whose_place_is_not_known_shows_nothing(monkeypatch):
    peak, free, _, asked = run_tied(blocks((3, 3, 3), (4, 4, 4), gap=3e-7), tied(SIDES, "b"))
    assert peak < 1e-3 and free
    monkeypatch.setattr(bonds, "nearest_on", lambda x, *_: bonds.Nearest(x, np.full(len(x), np.inf), np.full(len(x), -1), np.zeros((len(x), 3)), np.zeros(len(x), dtype=bool)))
    assert not free_of_stress(*asked)


def test_a_curved_triangle_that_is_not_shown_to_be_far_off_is_not_known(monkeypatch):
    mesh = tube(0.05, 0.02, 0.02, (2, 3, 1))
    face = mesh.nodes[mesh.tris[mesh.face_tris([2])]]
    x = face[:, 3:].mean(axis=1) * [1.0 + 1e-4, 1.0 + 1e-4, 1.0]  # 5 micrometres outside
    assert nearest_on(x, face, 1e-6).none.all()
    monkeypatch.setattr(bonds, "_beyond", lambda x, *_: np.zeros(len(x), dtype=bool))
    near = nearest_on(x, face, 1e-6)
    assert (near.tri == -1).all() and not near.none.any()


# ----------------------------------------------------------------------------- a bond that is written and does not hold
WARMER = STEEL.model_copy(update={"thermal_expansion": 2.4e-5})


@pytest.mark.ccx
@pytest.mark.parametrize("second", [WARMER, STEEL], ids=["two materials", "one material"])
def test_a_bond_that_tied_nothing_fails_the_card(second):
    """Faces 0.5 mm apart: CalculiX ties none of the 81 nodes and only says so in its log. Each block grows freely, where the bond makes 154 MPa in two
    materials. The card had no failed check, and the assumptions said that the nodes follow the other side."""
    materials = {1: STEEL, 2: second}
    apart, together = (run_tied(blocks((3, 3, 3), (4, 4, 4), gap=gap), tied(SIDES, "b"), materials) for gap in (5e-4, 0.0))
    said = check(apart[2], BOND_HELD)
    assert apart[0] < 1.0 and apart[2].status == "fail" and BONDS_TIED not in apart[3][3].meta
    assert said.status == "fail" and "none of the 81 nodes of side b, up to 0.5 mm" in said.message and "as if they were not joined" in said.message
    assert said.details["bonds"] == [{"contact": 0, "side": "b", "nodes": 81, "tied_at_most": 0, "loose": 81, "gap": pytest.approx(5e-4)}]
    assert check(together[2], BOND_HELD) is None and together[3][3].meta[BONDS_TIED] and (together[0] > 1e8) == (second is WARMER)


@pytest.mark.ccx
def test_a_bond_whose_nodes_all_lie_beside_the_other_side_is_named():
    """A small block on one large cell: no node of the plate is under it, so tying the nodes of the plate ties nothing."""
    mesh = blocks((1, 1, 1), (2, 1, 1), (0.02, 0.1, 0.1), (0.05, 0.03, 0.03), (0.055, 0.01))
    wrong, right = (check(run_tied(mesh, tied((1, 3, 5), side, [Fixed(faces=FacesById(ids=[8]))]))[2], BOND_HELD) for side in "ab")
    assert right is None and wrong.status == "fail" and wrong.details["bonds"][0]["loose"] == 0
    assert "lies opposite the other side" in wrong.message and "ccx_contact_dependent'] to 'b'" in wrong.message


@pytest.mark.ccx
def test_a_node_near_enough_and_still_not_tied_is_seen_by_how_it_moves():
    """A gap of 0.3 micrometres is below the rounding of the result file, but the study allows CalculiX 0.01 only."""
    mesh = blocks((3, 3, 3), (4, 4, 4), gap=3e-7)
    spec = tied(SIDES, "b")
    strict = spec.model_copy(update={"solver": SolverOptions(extra={**spec.solver.extra, "ccx_contact_tie_position_tolerance": 1e-8})})
    materials = {1: STEEL, 2: WARMER}
    loose, held = run_tied(mesh, strict, materials), run_tied(mesh, spec, materials)
    assert loose[0] < 1.0 and check(loose[2], BOND_HELD).status in ("fail", "warn") and held[0] > 1e8 and check(held[2], BOND_HELD) is None
    if check(loose[2], BOND_HELD).status == "warn":  # the nodes with a support cannot be asked
        assert check(loose[2], BOND_HELD).details["bonds"][0]["loose"] > 40


@pytest.mark.ccx
def test_a_bond_that_left_out_some_of_its_nodes_is_a_warning():
    """The second block has a step of 1 mm in the bonded face."""
    mesh = blocks((3, 3, 3), (4, 4, 4))
    x = mesh.nodes.copy()
    back = (np.arange(len(x)) >= box_mesh((0.05,) * 3, (3, 3, 3)).n_nodes) & (x[:, 0] < 0.05 + 1e-9) & (x[:, 2] > 0.03)
    x[back, 0] += 1e-3
    _, _, told, asked = run_tied(dataclasses.replace(mesh, nodes=x), tied(SIDES, "b"), {1: STEEL, 2: WARMER})
    said = check(told, BOND_HELD)
    row, = said.details["bonds"]
    assert said.status == "warn" and row["loose"] == int(back.sum()) == row["nodes"] - row["tied_at_most"] and row["gap"] == pytest.approx(1e-3)
    assert asked[3].meta[BONDS_TIED] and "the bond is weaker there" in said.message


def test_a_bond_that_holds_gets_no_check():
    mesh = blocks((3, 3, 3), (4, 4, 4))
    assert tie_states(mesh, tied(SIDES, "b"), [{"index": 0, "method": "tied_contact", "dependent": "b"}], None) == []
    state, = tie_states(mesh, tied(SIDES, "b"), [{"index": 0, "method": "tie", "dependent": "b"}], None)
    assert (state.nodes, state.tied, state.loose, state.gap) == (81, 81, 0, 0.0) and bond_checks([state]) == []


# ----------------------------------------------------------------------------- a stress lost beside the heat
def test_an_old_record_of_the_temperatures_still_gives_the_size_of_the_heat_stress():
    """One range for all bodies, as results were stored before: not enough for a proof, but a true zero must not fail with it."""
    spec = study(supports=BARS_SLIDE, loads=[TemperatureFromResult(bodies=BodiesById(ids=[1, 2]), result_id="heat")])
    materials = {1: STEEL, 2: STEEL}
    spec, result = solved(BARS, spec, materials, temperatures={"heat": np.full(BARS.n_nodes, 343.15)}, confidence=False)
    step, every = result.steps[-1], np.arange(BARS.n_tets)
    for record, proof, held in (({"1": [50.0, 50.0], "2": [50.0, 50.0]}, True, 126e6), ([50.0, 50.0], False, 126e6), ([-60.0, 50.0], False, 151.2e6), (None, False, 0.0)):
        step.meta[CHANGE_RANGE] = record
        assert free_of_stress(BARS, spec, materials, step) == proof
        assert heat_stress(BARS, spec, materials, step, every) == pytest.approx(held)


@pytest.mark.ccx
def test_the_words_beside_a_lost_stress_say_whether_a_load_acts():
    pull = ForceLoad(faces=F("x1"), vector=(0.1 * BOX[1] * BOX[2], 0, 0))  # 0.1 Pa
    mesh = box_mesh(BOX, (3, 2, 2))
    peak, _, told = run(mesh, study(supports=SLIDING, loads=[heated(), pull]), {1: STEEL}, "ccx")
    assert peak == pytest.approx(0.1, rel=0.01) and told.status == "warn" and "cannot be told from zero" in told.message
    assert "A load acts as well" in told.message and "does not show whether the part is free" not in told.message
    # heating and cooling by the same amount leave nothing that could hide it: the right result keeps its pass
    peak, _, told = run(mesh, study(supports=SLIDING, loads=[heated(), heated(by=-50.0), pull]), {1: STEEL}, "ccx")
    assert peak == pytest.approx(0.1, rel=0.01) and told.status == "pass"


def test_the_nearest_point_of_a_curved_face():
    """Against 30,000 points of the face, 0.1 mm apart, from places up to 0.03 mm off it."""
    mesh = tube(0.05, 0.02, 0.02, (2, 3, 1))
    tris = mesh.nodes[mesh.tris[mesh.face_tris([2])]]
    w = np.array([(i, j, 400 - i - j) for i in range(0, 401, 4) for j in range(0, 401 - i, 4)]) / 400.0
    shape = np.column_stack([w * (2 * w - 1), 4 * w * w[:, [1, 2, 0]]])
    points = np.einsum("qa,mai->mqi", shape, tris).reshape(-1, 3)
    rng = np.random.default_rng(0)
    x = points[rng.integers(0, len(points), 1000)] + rng.normal(size=(1000, 3)) * 1e-5
    least = np.array([np.linalg.norm(points - p, axis=1).min() for p in x])
    found = nearest_on(x, tris).off
    assert (found <= least + 1e-12).all() and np.abs(nearest_on(points[::97], tris).point - points[::97]).max() < 1e-12


# ----------------------------------------------------------------------------- the proof: what stands in solver.extra
ACTS = {"explicit_initial_velocity": [1.0, 0.0, 0.0], "explicit_general_contact": True, "explicit_body_acceleration": [{"acceleration": [1e5, 0, 0]}],
        "explicit_rigid_walls": [{"point": [BOX[0] - 1e-5, 0, 0], "normal": [-1, 0, 0]}]}


def event(extra) -> StudySpec:
    return study("quasi_static", supports=SLIDING, loads=[], transient=TransientOptions(duration=1e-3, scheme="explicit"), extra=extra)


def test_the_keys_that_act_are_those_of_the_explicit_engine():
    assert set(ACTING_KEYS) == set(ACTS) and set(TOUCHING_KEYS) < set(ACTING_KEYS)
    # every key of the engine is here or sets how it computes: a new key has to be sorted into one of the two
    how = ("pressure", "material_model", "mass_scaling_dt", "quasi_static_steps", "dt_safety", "bulk_viscosity", "energy_", "store_ip_fields", "max_chunk_steps", "contact_")
    assert {key for key in EXTRA_OPTIONS if not key.removeprefix("explicit_").startswith(how)} == set(ACTING_KEYS)


@pytest.mark.parametrize("key", ACTING_KEYS)
def test_a_load_that_stands_in_the_extra_settings_is_a_load(key):
    mesh, materials = box_mesh(BOX, (3, 2, 2)), {1: STEEL}
    step = solved(mesh, study(supports=SLIDING), materials, confidence=False)[1].steps[-1]  # nothing acts: exactly zero
    spec = event({key: ACTS[key]})
    assert acts_from_extra(spec) == (key,) and can_touch(spec) == (key in TOUCHING_KEYS)
    assert free_of_stress(mesh, event({}), materials, step) and not free_of_stress(mesh, spec, materials, step)
    warm = event({key: ACTS[key]}).model_copy(update={"loads": [heated()]})
    assert free_of_stress(mesh, warm.model_copy(update={"solver": SolverOptions()}), materials, step) and not free_of_stress(mesh, warm, materials, step)


# ----------------------------------------------------------------------------- the proof: temperatures
@pytest.mark.parametrize("backend", BACKENDS)
def test_a_little_heat_makes_a_stress_and_an_even_temperature_none(backend):
    """1 mW in the box makes a parabola of 0.8 mK: 800 Pa. A result file of CalculiX holds 343.150 for every node of it."""
    mesh, held = box_mesh(BOX, (3, 2, 2)), FixedTemperature(faces=F("x0"), temperature=343.15)
    spec = study("thermal_stress", supports=SLIDING, thermal=[held, InternalHeat(bodies=BodiesById(ids=[1]), power=1e-3)])
    peak, free, told = run(mesh, spec, {1: HOT}, backend)
    assert peak == pytest.approx(800.0, rel=0.1) and not free and told.status != "info"
    peak, free, told = run(mesh, study("thermal_stress", supports=SLIDING, thermal=[held]), {1: HOT}, backend)
    assert peak < 1.0 and free and told.status == "info"


@pytest.mark.parametrize("backend", BACKENDS)
def test_temperatures_of_a_result_are_judged_as_they_were_given(backend):
    """Even but for 0.05 mK, which 6 digits do not show: 43 Pa."""
    mesh, spec = box_mesh(BOX, (3, 2, 2)), study(supports=SLIDING, loads=[TemperatureFromResult(bodies=BodiesById(ids=[1]), result_id="heat")])
    even = np.full(mesh.n_nodes, 343.15)
    peak, free, _ = run(mesh, spec, {1: STEEL}, backend, temperatures={"heat": even + 5e-5 * (mesh.nodes[:, 0] / BOX[0]) ** 2})
    assert peak == pytest.approx(43.3, rel=0.02) and not free
    peak, free, _ = run(mesh, spec, {1: STEEL}, backend, temperatures={"heat": even})
    assert peak < 1.0 and free


BARS = side_by_side(box_mesh((0.1, 0.02, 0.02), (5, 2, 2)), box_mesh((0.1, 0.02, 0.02), (5, 2, 2), origin=(0.0, 0.1, 0.0)))
BARS_SLIDE = [Frictionless(faces=FacesById(ids=[1, 3, 5, 7, 9, 11]))]


@pytest.mark.parametrize("backend", BACKENDS)
def test_two_separate_parts_may_have_a_temperature_each(backend):
    """Two bars that do not touch, at 343 and 363 K: free of stress. CalculiX leaves 1e-6 Pa, which failed. A little heat in one of them does count."""
    warm = [FixedTemperature(faces=F("x0"), temperature=343.0), FixedTemperature(faces=FacesById(ids=[7]), temperature=363.0)]
    heat = InternalHeat(bodies=BodiesById(ids=[2]), power=1e-3)
    apart = Convection(faces=FacesById(ids=[8]), coefficient=100.0, ambient_temperature=343.0)
    for more, zero in (([], True), ([heat], False), ([apart], False)):
        peak, free, told = run(BARS, study("thermal_stress", supports=BARS_SLIDE, thermal=[*warm, *more]), {1: HOT, 2: HOT}, backend)
        assert free == zero and (told.status == "info") == zero and (peak < 1e-3 if zero else peak > 100.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_temperatures_of_a_result_may_act_on_one_of_two_parts(backend):
    spec = study(supports=BARS_SLIDE, loads=[TemperatureFromResult(bodies=BodiesById(ids=[1]), result_id="heat")])
    even = np.full(BARS.n_nodes, 343.15)
    for values, zero in ((even, True), (even + 1e-3 * (BARS.nodes[:, 0] / 0.1) ** 2, False)):
        peak, free, told = run(BARS, spec, {1: STEEL, 2: STEEL}, backend, temperatures={"heat": values})
        assert free == zero and (told.status == "info") == zero and (peak < 1e-3 if zero else peak > 100.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_static_study_takes_every_load_in_full_whatever_its_amplitude(backend):
    warm = heated().model_copy(update={"amplitude": "a"})
    spec = study(supports=SLIDING, loads=[warm], amplitudes=[Amplitude(name="a", points=[(0, 0), (1, 1)])])
    peak, free, told = run(box_mesh(BOX, (3, 2, 2)), spec, {1: STEEL}, backend)
    assert peak < 1.0 and free and told.status == "info"


# ----------------------------------------------------------------------------- the check of the solve
def warm_at(spec) -> StudySpec:
    """The same study as a thermal_stress one, at its reference temperature all over."""
    return StudySpec.model_validate({**spec.model_dump(), "type": "thermal_stress", "reference_temperature": 293.15,
                                     "thermal": [FixedTemperature(faces=F("z0"), temperature=293.15).model_dump()]})


def glued(spec) -> StudySpec:
    """The same study with a bond between faces that are one mesh already."""
    return spec.model_copy(update={"contacts": [Contact(kind="bonded", faces_a=F("x1"), faces_b=F("x1"))]})


@pytest.mark.parametrize("change", [warm_at, glued])
def test_the_solve_is_checked_with_temperatures_and_with_bonds_of_shared_nodes(change):
    """The block of ``test_card_solver_error``, moved by 0.1 m: 390 kPa instead of 12, which had a small error on the card in these two studies."""
    (_, wrong), (_, right) = (solved(FLAT, change(moved(0.1, Gravity())), {1: HOT}, o) for o in (ITERATIVE, DIRECT))
    peak = check(wrong.confidence, "stress_peak")
    assert peak.details["peak"] > 10 * check(right.confidence, "stress_peak").details["peak"]
    assert peak.status == "warn" and "cannot tell" in peak.message and wrong.confidence.error_band["stress"] is None
    assert check(right.confidence, "stress_peak").details["solve_error"] < 1e-2


def test_a_solve_that_cannot_be_checked_is_said_on_the_card():
    in_tension = study(supports=SLIDING, loads=[ForceLoad(faces=F("x1"), vector=(1e3, 0, 0))])
    for mesh, spec, singular in ((FLAT, moved(0.01, Gravity()), True), (box_mesh(BOX, (3, 2, 2)), in_tension, False)):
        spec, result = solved(mesh, spec, {1: STEEL}, confidence=False)
        step = result.steps[-1]
        assert "solve_not_checked" not in peak_stress_evidence(mesh, {1: STEEL}, step, spec).details
        del step.node_fields["reaction_force"]
        found = peak_stress_evidence(mesh, {1: STEEL}, step, spec)
        told, = found.checks("accurate")
        assert "solve_error" not in found.details and bool(found.singular) == singular
        assert "could not be checked: the result holds no reaction forces" in told.message
    assert not share_nodes(FLAT, Contact(kind="bonded", faces_a=F("x0"), faces_b=F("x1")))


def test_a_right_result_of_a_rough_solve_is_a_warning_about_the_solver():
    """A layer of 1 mm under a block that hangs in its own weight, moved by 20 mm: rho g h, right to 2.2 percent. The solve may have left 14
    percent, the mesh 3. The card failed it and asked for a finer mesh."""
    mesh = stretched_z(box_mesh((0.1, 0.05, 0.05), (6, 3, 3)), 0.05, 1e-3, 0.05 / 3)
    spec = study(supports=[Displacement(faces=F("x0"), ux=0.02), Frictionless(faces=F("y0", "z0"))], loads=[Gravity()])
    card = solved(mesh, spec, {1: STEEL}, ITERATIVE)[1].confidence
    peak = check(card, "stress_peak")
    off = abs(peak.details["peak"] / (STEEL.density * 9.80665 * 0.05) - 1)
    assert off < 0.05 and 0.1 < peak.details["solve_error"] < 0.2 and peak.value == peak.details["solve_error"]
    assert peak.status == "warn" and "the solver may have left" in peak.message and "a finer mesh does not help" in peak.message
    assert card.error_band["stress"] > off


def test_an_error_of_the_mesh_is_named_beside_one_of_the_solve():
    """Above ``SOLVE_LIMIT`` it stays a warning: the estimate for the mesh is read from the stress that may be error, and in 62 of 62 parts under even
    pressure, whose von Mises stress is zero, that ``pcg_amg`` left out of balance it said more than 10 percent. A failure there would be wrong."""
    both = stress_peak_gate(1e4, "", 0.3, unsolved=0.4)
    assert both.status == "warn" and "estimated error of the mesh is 30 percent" in both.message and "refine the mesh" in both.message
    assert "error of the mesh" not in stress_peak_gate(1e4, "", 0.03, unsolved=0.4).message
    two = stress_peak_gate(1e4, "", 0.09, solve_error=0.12)
    assert two.status == "warn" and "does not help" not in two.message and "Both have to get better" in two.message and "refine the mesh" in two.message
    assert "a finer mesh does not help" in stress_peak_gate(1e4, "", 0.03, solve_error=0.12).message


def test_a_part_under_even_pressure_does_not_fail_after_a_rough_solve():
    spec = study(supports=[Displacement(faces=F("x0"), ux=0.01), Frictionless(faces=F("y0", "z0"))], loads=[PressureLoad(faces=F("x1", "y1", "z1"), magnitude=1e6)])
    peak = check(solved(box_mesh(BOX, (5, 3, 2)), spec, {1: STEEL}, ITERATIVE)[1].confidence, "stress_peak")
    assert peak.details["mesh_error_at_peak" if "mesh_error_at_peak" in peak.details else "error_at_peak"] > 0.1
    assert peak.status == "warn" and "cannot tell" in peak.message and "estimated error of the mesh" in peak.message


def test_a_steep_peak_in_a_stress_that_may_be_error_is_no_singularity(monkeypatch):
    mesh = with_patch(box_mesh((0.05,) * 3, (4, 4, 4)), "z1", 1)
    before = check(card(mesh, SPOT), "stress_peak")
    monkeypatch.setattr(ev, "_left_by_the_solve", lambda *_, **__: 5.0)
    monkeypatch.setattr(ev, "_suspect", lambda *_: (ev._STEEP_TEXT, "point"))
    after = check(card(mesh, SPOT), "stress_peak")
    assert before.status == "fail" and after.status == "warn" and "cannot tell" in after.message
    assert after.details["singular"] is False and after.details["steep_peak"] is True  # no finding, and not lost either


def test_a_real_singularity_after_a_rough_solve_is_still_named():
    """1000 N on one triangle of a cube that is moved by 3 mm: 4.323 MPa, right to 1e-4, but ``pcg_amg`` at 1e-6 may have left 33 percent by the cautious
    estimate. The card did not speak of the climb into the node any more."""
    mesh = with_patch(box_mesh((0.05,) * 3, (4, 4, 4)), "z1", 1)
    spec = moved(3e-3, ForceLoad(faces=FacesById(ids=[7]), vector=(0, 0, -1000)))
    right, rough = (check(solved(mesh, spec, {1: STEEL}, o)[1].confidence, "stress_peak") for o in (DIRECT, {**ITERATIVE, "tolerance": 1e-6}))
    assert rough.details["peak"] == pytest.approx(right.details["peak"], rel=1e-3) and rough.details["solve_error"] > ev.SOLVE_LIMIT
    assert right.status == "fail" and "suspected singularity" in right.message and "steep_peak" not in right.details
    assert rough.status == "warn" and "cannot tell" in rough.message and "it is a singularity" in rough.message
    assert "climbs" not in stress_peak_gate(1e4, "", 0.3, unsolved=0.4).message


def test_an_in_house_nonlinear_result_says_that_its_solve_was_not_checked():
    spec = study("nonlinear_static", loads=[Gravity()], nonlinear={"large_deformation": False})
    peak = check(solved(box_mesh((0.2, 0.02, 0.02), (8, 2, 2)), spec, {1: STEEL})[1].confidence, "stress_peak")
    assert "could not be checked: the forces of a nonlinear step are not balanced here" in peak.message and "solve_error" not in peak.details


def test_both_readings_are_given_whatever_the_grade():
    for usual, wide, status in ((0.01, 0.04, "pass"), (0.03, 0.4, "warn"), (0.19, 1.0, "fail")):
        told = stress_peak_gate(1e4, "", usual, cautious_error=wide)
        assert told.status == status and told.value == wide and "wider of two readings" in told.message
        assert f"the usual estimate is {percent_text(usual)}" in told.message and f"the wider one, {percent_text(wide)}," in told.message
    assert "two readings" not in stress_peak_gate(1e4, "", 0.03).message and "two readings" not in stress_peak_gate(1e4, "", 0.03, cautious_error=0.03).message


def test_the_words_for_an_error_of_the_solver_and_for_a_wider_reading():
    solver = stress_peak_gate(1e4, "", 0.03, solve_error=0.15)
    assert solver.status == "warn" and solver.value == 0.15 and "Refine" not in solver.message
    assert stress_peak_gate(1e4, "", 0.03, solve_error=0.04).status == "pass"
    assert stress_peak_gate(1e4, "", 0.12, solve_error=0.15).status == "fail"  # an error of the mesh that fails by itself still fails
    wider = stress_peak_gate(1e4, "", 0.03, cautious_error=0.4)
    assert wider.status == "warn" and wider.value == 0.4 and "wider of two readings" in wider.message
    assert stress_peak_gate(1e4, "", 0.03, cautious_error=0.04).status == "pass" and stress_peak_gate(1e4, "", 0.12, cautious_error=0.4).status == "fail"


@pytest.mark.parametrize("tolerance", [1e-10, 1e-8, 1e-6])
def test_a_missing_reaction_is_not_hidden_by_what_an_iterative_solve_may_leave(tolerance):
    """100 N on a rubber cube beside a heated steel block. The allowance was 0.5, 44 and 7,400 N at these tolerances, so at the last one a
    reaction that was missing altogether was "a small load beside large thermal forces"."""
    low, high = (FacesById(ids=[BOX_FACES[n] + 6]) for n in ("z0", "z1"))
    mesh, materials = block_and_cube(0.1), {1: STEEL, 2: soft(1e6)}
    spec = study(supports=[*SLIDING, Fixed(faces=low)], loads=[heated(), ForceLoad(faces=high, vector=(0, 0, -100.0))])
    spec, result = solved(mesh, spec, materials, {**ITERATIVE, "tolerance": tolerance}, confidence=False)
    step, cube = result.steps[-1], mesh.nodes[:, 0] > 1.5
    kept = step.node_fields["reaction_force"].copy()
    for share, status in ((1.0, ("pass", "warn")), (0.5, ("fail",)), (0.0, ("fail",)), (2.0, ("fail",))):
        step.node_fields["reaction_force"] = np.where(cube[:, None], share * kept, kept)
        assert collect_evidence(mesh, spec, materials, result).equilibrium.checks()[0].status in status, share


# ----------------------------------------------------------------------------- the band at a loaded or free curved surface
@pytest.mark.parametrize(("inner", "divisions", "nu", "pressure"), [
    (0.83, (5, 8, 1), 0.4, (1e6, 0.0)), (0.81, (5, 6, 1), 0.49, (1e6, 0.0)), (0.918, (5, 10, 1), 0.4, (1e6, 0.0)), (0.915, (3, 4, 1), 0.3, (1e6, 0.0)),
    (0.928, (5, 3, 1), 0.4999, (1e6, 0.0)), (0.864, (5, 10, 1), 0.4, (0.0, 1e6)), (0.851, (5, 4, 1), 0.4, (4.16e6, 1e7)), (0.53, (2, 10, 1), 0.499, (9e5, 1e7)),
    (0.517, (2, 12, 1), 0.4999, (1e6, 0.0)),
])
def test_the_band_at_the_wall_of_a_pressed_tube_holds_lame(inner, divisions, nu, pressure):
    """All nine had a band below their true error, by up to 2.8 times, and seven of them a pass."""
    peak, band, truth = pressed_tube(inner, divisions, nu, *pressure)
    off = abs(peak.details["peak"] / truth - 1)
    assert band is not None and off < band and (peak.status != "pass" or off < 0.05)


def round_bar(across, along, length=4.0) -> Mesh:
    """Radius 1 m, mapped from a square: nearly flat corners at 45 degrees."""
    box = box_mesh((2.0, 2.0, 1.0), (across, across, along), origin=(-1.0, -1.0, 0.0))
    x, y, z = box.nodes.T
    return dataclasses.replace(box, nodes=np.column_stack([x * np.sqrt(1 - y * y / 2), y * np.sqrt(1 - x * x / 2), length * z]))


@pytest.mark.parametrize("nu", [0.3, 0.45])
@pytest.mark.parametrize(("across", "along"), [(3, 6), (5, 5), (6, 6), (7, 7)])
def test_the_band_of_a_round_bar_in_torsion_holds_the_truth(across, along, nu):
    """1e6 N m: tau = 2 T / (pi r^3), times the square root of 3. The peak at the loaded end was 5 to 16 percent too high, with a band up to 3 times too
    small and mostly a pass."""
    spec = study(supports=[Fixed(faces=F("z0"))], loads=[MomentLoad(faces=F("z1"), vector=(0, 0, 1e6))])
    card = solved(round_bar(across, along), spec, {1: soft(1e7, nu)})[1].confidence
    peak = check(card, "stress_peak")
    off = abs(peak.details["peak"] / (np.sqrt(3.0) * 2e6 / np.pi) - 1)
    assert 0.03 < off < card.error_band["stress"] and (peak.status != "pass" or off < 0.05)


def test_a_free_side_is_read_where_the_traction_of_a_moment_does_not_fit_it():
    """At the corner of a flat bar in torsion ``w x r`` asks for a shear that the free sides do not allow. The stress still misses the zero on those."""
    spec = study(supports=[Fixed(faces=F("x0"))], loads=[MomentLoad(faces=F("x1"), vector=(5.0, 0, 0))])
    peak = check(solved(box_mesh((0.2, 0.04, 0.01), (8, 4, 1)), spec, {1: soft(2e11, 0.3)})[1].confidence, "stress_peak")
    assert peak.details["missed_traction"] > 0.2 and peak.value > 0.4 and peak.status == "fail"


def test_the_traction_of_a_moment_is_the_one_that_loads_the_mesh():
    """Bending of a square bar: sigma = 6 M / a^3 at the edge, by hand, and the whole field w x r adds up to the nodal forces of the load."""
    mesh, load = box_mesh((0.2, 0.02, 0.02), (6, 3, 3)), MomentLoad(faces=F("x1"), vector=(0, 5.0, 0))
    assert ev._moment_traction(mesh, load, np.array([0.2, 0.01, 0.02])) == pytest.approx([6 * 5.0 / 0.02**3, 0, 0], abs=1e-3)
    assert ev._moment_traction(mesh, load, np.array([0.2, 0.0, 0.01])) == pytest.approx([0, 0, 0], abs=1e-3)


@pytest.mark.ccx
def test_the_same_band_holds_for_calculix():
    spec = study(supports=[Frictionless(faces=F("y0", "y1", "z0", "z1"))], loads=[PressureLoad(faces=F("x0"), magnitude=1e6)])
    material = soft(1e7, 0.4)
    peak, _, told = run(tube(1.0, 0.082, 0.2, (5, 10, 1)), spec, {1: material}, "ccx")
    assert abs(peak / lame(0.918, 1e6, 0.0, 0.4) - 1) < told.details["error_at_peak"] / 0.73


@pytest.mark.parametrize("options", SOLVERS)
def test_a_flat_part_that_is_exact_is_not_warned_about_its_surface(options):
    """A bar in tension: every face is free or carries the load as given, and the mesh holds the answer."""
    spec = study(supports=SLIDING, loads=[ForceLoad(faces=F("x1"), vector=(1e3, 0, 0)), PressureLoad(faces=F("y1"), magnitude=1e5)])
    peak = check(solved(box_mesh(BOX, (3, 2, 2)), spec, {1: STEEL}, options)[1].confidence, "stress_peak")
    assert peak.status == "pass" and peak.value < 1e-6 and peak.details.get("missed_traction", 0.0) < 1e-6


def test_a_surface_is_only_asked_where_its_load_is_known():
    mesh, materials = box_mesh(BOX, (3, 2, 2)), {1: STEEL}
    load = ForceLoad(faces=F("x1"), vector=(1e3, 0, 0))

    def asked(spec, node, solved_as=None):
        step = solved(mesh, solved_as or spec, materials, confidence=False)[1].steps[-1]
        return _missed_traction(mesh, spec, materials, step, step.node_fields["stress"], node, np.flatnonzero((mesh.tets == node).any(axis=1)))

    def at(*point) -> int:
        return int(np.argmin(np.linalg.norm(mesh.nodes - point, axis=1)))

    pulled = study(supports=SLIDING, loads=[load])
    assert asked(pulled, at(BOX[0], 0.03, 0.02)) < 1.0 and asked(pulled, at(BOX[0], BOX[1], BOX[2])) < 1.0  # Pa, beside 417 kPa
    assert asked(pulled, at(0, 0.03, 0.02)) is None  # inside a support
    sheared = study(supports=[Fixed(faces=F("x0"))], loads=[ForceLoad(faces=F("x1"), vector=(0, 1e3, 0))])
    assert asked(sheared, at(BOX[0], BOX[1], 0.02)) is None  # a shear that ends at a free edge: no stress gives both
    assert asked(study(supports=SLIDING), at(BOX[0], 0.03, 0.02), solved_as=pulled) is None  # the load that acts is not in the study


def test_a_curved_part_with_a_bond_or_two_bodies_is_not_asked():
    mesh = ring((2, 3, 1))
    two = dataclasses.replace(mesh, tet_body=np.where(mesh.nodes[mesh.tets[:, :4]].mean(axis=1)[:, 2] > 0.1, 2, 1).astype(mesh.tet_body.dtype))
    spec = study(supports=[Frictionless(faces=F("y0", "y1", "z0", "z1"))], loads=[PressureLoad(faces=F("x0"), magnitude=1e6)])
    materials = {1: STEEL, 2: STEEL}
    spec, result = solved(two, spec, materials, confidence=False)
    found = peak_stress_evidence(two, materials, result.steps[-1], spec)
    shared = len(np.unique(two.tet_body[(two.tets == found.location["node"]).any(axis=1)])) > 1
    assert ("missed_traction" in found.details) == (not shared)
