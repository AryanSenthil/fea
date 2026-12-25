"""Error bands on values from real solves, against exact answers.

Six problems, each solved on a series of meshes with the finished assembly, constraint and recovery pieces:
a bar in tension and a slab with heat generation (the quadratic element holds both exactly), a thick
cylinder under pressure (Lame) and a plate with a hole (Kirsch) on curved meshes, a cantilever (whose
clamped end is singular in three dimensions) and a smooth manufactured field. For each: a displacement or
temperature, a stress or flux at a point, and the peak where it is regular. The references come from
``fea.verify.analytic`` and the manufactured field. The tests assert what the series show: the band holds
the exact answer wherever one is given, and no band is given where the changes do not shrink.
Formal orders of the quadratic tetrahedron: displacement and temperature 3, stress and heat flux 2.
"""

import math
from dataclasses import dataclass

import numpy as np
import pytest
from test_evidence import (
    MATERIALS,
    STEEL,
    by_name,
    card_of,
    faces,
    solve_static,
    static_study,
    thermal_result,
)

from fea.core.geometry import BodiesById
from fea.core.mesh import Mesh
from fea.core.results import ResultStep
from fea.core.study import (
    Convection,
    Fixed,
    FixedTemperature,
    ForceLoad,
    Frictionless,
    InternalHeat,
    MaterialAssignment,
    PressureLoad,
    StudySpec,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem import recovery
from fea.fem.assembly import assemble_stiffness
from fea.fem.constraints import build_constraints
from fea.fem.elemgeom import tri_geometry
from fea.fem.loads import assemble_loads
from fea.fem.shape import tri_rule_degree
from fea.results import singular
from fea.results.derive import von_mises
from fea.solvers.api import solve_linear
from fea.studies.confidence import card_text
from fea.studies.errorband import ErrorBand, convergence_band, representative_size
from fea.studies.evidence import peak_stress_evidence
from fea.studies.gates import DEFAULTS, GateDefaults
from fea.verify import mms
from fea.verify.analytic import axial_bar, cantilever_beam, kirsch_plate, lame_cylinder, slab_conduction

LENGTH, SIDE, FORCE = 1.0, 0.1, -1000.0  # m, m, N: the cantilever of test_evidence, on other meshes
E, NU = STEEL.youngs_modulus, STEEL.poisson_ratio


@dataclass(frozen=True)
class Series:
    """One quantity on a series of meshes (coarse to fine), its band, and the reference it is compared with."""

    values: tuple[float, ...]
    sizes: tuple[float, ...]
    band: ErrorBand
    reference: float | None = None

    @property
    def true_error(self) -> float:
        """Relative difference between the finest-mesh value and the reference."""
        return abs(self.values[-1] - self.reference) / abs(self.values[-1])

    @property
    def holds(self) -> bool:
        """True when the band around the finest-mesh value contains the reference."""
        return self.band.band is not None and self.true_error <= self.band.band

    @property
    def margin(self) -> float:
        """Band over true error."""
        return self.band.band / self.true_error

    def pair(self, defaults: GateDefaults | None = None, *, coarse: bool = False) -> Series:
        """The two finest meshes alone, or the two coarsest."""
        pick = slice(0, 2) if coarse else slice(-2, None)
        return series(self.band.quantity, self.values[pick], self.sizes[pick], self.reference, defaults=defaults)


def series(quantity: str, values, sizes, reference=None, *, defaults: GateDefaults | None = None) -> Series:
    """The band of a mesh series; ``convergence_band`` wants the finest mesh first."""
    values, sizes = [float(v) for v in values], [float(h) for h in sizes]
    return Series(tuple(values), tuple(sizes), convergence_band(quantity, values[::-1], sizes[::-1], defaults=defaults),
                  reference)


def node_at(mesh: Mesh, point) -> int:
    """The one node at a point."""
    hit = np.flatnonzero(np.linalg.norm(mesh.nodes - np.asarray(point), axis=1) < 1e-9)
    assert len(hit) == 1, f"{len(hit)} nodes at {point}"
    return int(hit[0])


def mapped(divisions, transform) -> Mesh:
    """A box mesh on the unit cube whose nodes, mid-edge nodes included, are moved by ``transform``: curved elements."""
    base = box_mesh((1.0, 1.0, 1.0), divisions)
    mesh = Mesh(nodes=transform(base.nodes), tets=base.tets, tet_body=base.tet_body, tris=base.tris,
                tri_face=base.tri_face, tri_tet=base.tri_tet, tri_local=base.tri_local)
    mesh.validate()
    return mesh


def solve_with_load(mesh: Mesh, study: StudySpec, load: np.ndarray, *, rule_points: int = 4):
    """Displacement, nodal stress and a static step of a study under a given nodal load vector."""
    constraints = build_constraints(mesh, study)
    K_ff, f_f = constraints.reduce(assemble_stiffness(mesh, MATERIALS, rule_points=rule_points), load)
    u = constraints.expand(solve_linear(K_ff, f_f).x).reshape(-1, 3)
    stress, _ = recovery.nodal_stress(mesh, MATERIALS, u, rule_points=rule_points)
    _, stress_ip = recovery.strain_stress_ip(mesh, MATERIALS, u, rule_points=rule_points)
    step = ResultStep(index=0, kind="static", value=1.0, elem_fields={"stress_ip": stress_ip},
                      node_fields={"displacement": u, "stress": stress})
    return u, stress, step


# ----------------------------------------------------------------------------- bar and slab: exact on any mesh
BAR = (0.2, 0.04, 8000.0)  # length m, side m, end force N


@pytest.fixture(scope="module")
def bar_series():
    """A bar in tension on three meshes: end displacement, stress at the centre, peak von Mises stress."""
    length, side, force = BAR
    exact = axial_bar(length, side * side, E, end_force=force)
    levels, rows = (1, 2, 4), []
    for k in levels:
        mesh = box_mesh((length, side, side), (5 * k, k, k))
        study = static_study("bar", [Frictionless(faces=faces(n)) for n in ("x0", "y0", "z0")],
                             [ForceLoad(faces=faces("x1"), vector=(force, 0.0, 0.0))])
        step = solve_static(mesh, study).steps[0]
        u, stress = step.node_fields["displacement"], step.node_fields["stress"]
        rows.append((u[node_at(mesh, (length, side / 2, side / 2)), 0],
                     stress[node_at(mesh, (length / 2, side / 2, side / 2)), 0], von_mises(stress).max()))
    sizes = [side / k for k in levels]
    return {"end displacement": series("displacement", [r[0] for r in rows], sizes, exact.values["elongation"]),
            "stress at centre": series("stress", [r[1] for r in rows], sizes, force / side**2),
            "peak von Mises": series("stress", [r[2] for r in rows], sizes, force / side**2)}


SLAB = (0.1, 0.05, 2.0e6, 500.0, 300.0, 400.0)  # thickness m, side m, heat W/m^3, film W/(m^2 K), ambient K, wall K


@pytest.fixture(scope="module")
def slab_series():
    """A slab with heat generation, a fixed face and a cooled face: temperature rise, heat flux, peak rise."""
    length, side, heat, film, ambient, wall = SLAB
    exact = slab_conduction(length, STEEL.conductivity, left=("temperature", wall), right=("film", film, ambient),
                            heat_generation=heat)
    centre = (length / 2, side / 2, side / 2)
    levels, rows = (1, 2, 4), []
    for k in levels:
        mesh = box_mesh((length, side, side), (4 * k, 2 * k, 2 * k))
        study = StudySpec(name="slab", type="thermal", materials=[MaterialAssignment(material="steel")], thermal=[
            FixedTemperature(faces=faces("x0"), temperature=wall),
            Convection(faces=faces("x1"), coefficient=film, ambient_temperature=ambient),
            InternalHeat(bodies=BodiesById(ids=[1]), power=heat * length * side * side)])
        step = thermal_result(mesh, study).steps[0]
        t, q = step.node_fields["temperature"], step.node_fields["heat_flux"]
        rows.append((t[node_at(mesh, centre)] - ambient, q[node_at(mesh, centre), 0], t.max() - ambient))
    sizes = [side / (2 * k) for k in levels]
    profile = exact.fields["temperature"](np.linspace(0.0, length, 2001))
    mid = np.array([length / 2])
    return {"temperature rise": series("temperature", [r[0] for r in rows], sizes, float(exact.fields["temperature"](mid)[0]) - ambient),
            "heat flux": series("heat_flux", [r[1] for r in rows], sizes, float(exact.fields["heat_flux"](mid)[0])),
            "peak temperature rise": series("temperature", [r[2] for r in rows], sizes, float(profile.max()) - ambient)}


def test_bar_and_slab_are_exact_on_every_mesh_and_the_band_says_round_off_not_zero(bar_series, slab_series):
    for name, s in {**bar_series, **slab_series}.items():
        assert s.band.convergence == "converged" and s.band.n_meshes == 3, name
        assert s.true_error < 1e-10 and s.band.band == DEFAULTS.round_off_band and s.holds, name  # 1e-9: never "exact"
        assert s.pair().band.band == DEFAULTS.round_off_band and s.pair().holds, name  # two meshes say the same
    assert slab_series["heat flux"].band.order_used is None  # nothing to fit: the three values are one number
    assert "same on all three meshes to within round-off" in bar_series["peak von Mises"].band.detail


# ----------------------------------------------------------------------------- thick cylinder under pressure (Lame)
BORE, RIM, WALL_DEPTH, PRESSURE = 0.1, 0.2, 0.05, 50e6  # m, m, m, Pa


def ring(p: np.ndarray) -> np.ndarray:
    """Quarter of a thick ring: box x to the radius, y to the angle, z to the depth."""
    r, angle = BORE + (RIM - BORE) * p[:, 0], 0.5 * math.pi * p[:, 1]
    return np.column_stack([r * np.cos(angle), r * np.sin(angle), WALL_DEPTH * p[:, 2]])


def lame_study() -> StudySpec:
    return static_study("lame", [Frictionless(faces=faces(n)) for n in ("y0", "y1", "z0", "z1")],
                        [PressureLoad(faces=faces("x0"), magnitude=PRESSURE)])


def lame(levels) -> dict:
    """The pressurised ring on meshes ``k`` deep: bore displacement, hoop stress mid-wall and at the bore, peak."""
    exact = lame_cylinder(BORE, RIM, inner_pressure=PRESSURE, youngs_modulus=E, poisson_ratio=NU, ends="plane_strain")
    c, mid = math.cos(math.pi / 4), 0.5 * (BORE + RIM)
    volume = math.pi / 4 * (RIM**2 - BORE**2) * WALL_DEPTH
    rows, sizes, solved = [], [], []
    for k in levels:
        mesh = mapped((2 * k, 4 * k, k), ring)
        u, s, step = solve_with_load(mesh, lame_study(), assemble_loads(mesh, lame_study(), MATERIALS))
        n, m = node_at(mesh, (BORE * c, BORE * c, WALL_DEPTH / 2)), node_at(mesh, (mid * c, mid * c, WALL_DEPTH / 2))
        hoop = 0.5 * (s[:, 0] + s[:, 1]) - s[:, 3]  # on the 45 degree plane
        rows.append((math.hypot(u[n, 0], u[n, 1]), hoop[m], hoop[n], von_mises(s).max()))
        sizes.append(representative_size(mesh.n_tets, volume))
        solved.append((mesh, step))
    peak = float(von_mises(exact.fields["stress"](np.array([BORE]), np.array([0.0]), np.array([0.0])))[0])
    return {"bore displacement": series("displacement", [r[0] for r in rows], sizes, float(exact.fields["radial_displacement"](BORE))),
            "hoop stress mid-wall": series("stress", [r[1] for r in rows], sizes, float(exact.fields["hoop_stress"](mid))),
            "hoop stress at bore": series("stress", [r[2] for r in rows], sizes, float(exact.fields["hoop_stress"](BORE))),
            "peak von Mises": series("stress", [r[3] for r in rows], sizes, peak), "solved": solved}


@pytest.fixture(scope="module")
def lame_series():
    return lame((1, 2, 4))


# ----------------------------------------------------------------------------- plate with a hole (Kirsch)
HOLE, HALF_WIDTH, PLATE_DEPTH, TENSION = 0.1, 0.4, 0.05, 100e6  # m, m, m, Pa


def plate(p: np.ndarray, grade: float = 2.0) -> np.ndarray:
    """Quarter of a square plate with a round hole: box x from the hole to the edge (graded), y to the angle."""
    angle = 0.5 * math.pi * p[:, 1]
    c, s = np.cos(angle), np.sin(angle)
    g = (np.exp(grade * p[:, 0]) - 1.0) / (math.exp(grade) - 1.0)
    r = HOLE + (HALF_WIDTH / np.maximum(c, s) - HOLE) * g
    return np.column_stack([r * c, r * s, PLATE_DEPTH * p[:, 2]])


def traction_load(mesh: Mesh, face_ids, stress_at) -> np.ndarray:
    """Consistent nodal load of the traction of an exact stress field on faces, curved faces included."""
    tris = mesh.tris[mesh.face_tris(face_ids)].astype(np.int64)
    points, weights = tri_rule_degree(6)
    shape, w_area, normal, xq = tri_geometry(mesh.nodes, tris, points, weights)
    s = stress_at(xq.reshape(-1, 3)).reshape(*xq.shape[:2], 6)
    n0, n1, n2 = normal[..., 0], normal[..., 1], normal[..., 2]
    t = np.stack([s[..., 0] * n0 + s[..., 3] * n1 + s[..., 5] * n2, s[..., 3] * n0 + s[..., 1] * n1 + s[..., 4] * n2,
                  s[..., 5] * n0 + s[..., 4] * n1 + s[..., 2] * n2], axis=-1)
    f = np.zeros((mesh.n_nodes, 3))
    np.add.at(f, tris, np.einsum("tq,qa,tqi->tai", w_area, shape, t))
    return f.ravel()


def kirsch_study() -> StudySpec:
    return static_study("kirsch", [Frictionless(faces=faces(n)) for n in ("y0", "y1", "z0", "z1")], [])


def kirsch(levels) -> dict:
    """The plate under the exact far-field tractions: hole displacement, stress away from and at the hole, peak."""
    exact = kirsch_plate(TENSION, HOLE, youngs_modulus=E, poisson_ratio=NU, plane="strain")
    volume = (HALF_WIDTH**2 - math.pi * HOLE**2 / 4) * PLATE_DEPTH

    def stress_at(p):
        return exact.fields["stress"](p[:, 0], p[:, 1])

    top = plate(np.array([[0.0, 1.0, 0.5]]))[0]  # the top of the hole, where the stress is three times the tension
    away = plate(np.array([[0.5, 1.0, 0.5]]))[0]  # above it, half way out in the mapping
    rows, sizes, solved = [], [], []
    for k in levels:
        mesh = mapped((4 * k, 4 * k, k), plate)
        u, s, step = solve_with_load(mesh, kirsch_study(), traction_load(mesh, [BOX_FACES["x1"]], stress_at))
        a, b = node_at(mesh, top), node_at(mesh, away)
        rows.append((u[a, 1], s[b, 0], s[a, 0], von_mises(s).max()))
        sizes.append(representative_size(mesh.n_tets, volume))
        solved.append((mesh, step))
    angle = np.linspace(0.0, math.pi / 2, 2001)
    peak = float(von_mises(exact.fields["stress"](HOLE * np.cos(angle), HOLE * np.sin(angle))).max())
    moved = float(exact.fields["displacement"](np.array([top[0]]), np.array([top[1]]))[0, 1])
    return {"hole displacement": series("displacement", [r[0] for r in rows], sizes, moved),
            "stress away from hole": series("stress", [r[1] for r in rows], sizes, float(stress_at(away[None])[0, 0])),
            "stress at hole top": series("stress", [r[2] for r in rows], sizes, float(stress_at(top[None])[0, 0])),
            "peak von Mises": series("stress", [r[3] for r in rows], sizes, peak), "solved": solved}


@pytest.fixture(scope="module")
def kirsch_series():
    return kirsch((1, 2, 4))


# ----------------------------------------------------------------------------- cantilever
def cantilever(k: int):
    """The cantilever with k elements across its depth: mesh, study and solved result."""
    mesh = box_mesh((LENGTH, SIDE, SIDE), (10 * k, k, k))
    return mesh, cantilever_study(), solve_static(mesh, cantilever_study())


def cantilever_study() -> StudySpec:
    return static_study("cantilever", [Fixed(faces=faces("x0"))], [ForceLoad(faces=faces("x1"), vector=(0.0, FORCE, 0.0))])


def cantilever_values(mesh, step) -> dict[str, float]:
    u, stress = step.node_fields["displacement"], step.node_fields["stress"]
    top = np.flatnonzero(np.isclose(mesh.nodes, (LENGTH / 2, SIDE, SIDE / 2)).all(axis=1))
    return {"tip": float(u[np.isclose(mesh.nodes[:, 0], LENGTH), 1].mean()),  # mean deflection of the loaded face
            "fibre": float(stress[top, 0].mean()),  # bending stress on the top fibre, half way along
            "peak": float(von_mises(stress).max())}


def beam_theory():
    shear = 10 * (1 + NU) / (12 + 11 * NU) * E / (2 * (1 + NU)) * SIDE**2  # kappa G A
    return cantilever_beam(LENGTH, E, SIDE**4 / 12, end_force=FORCE, shear_stiffness=shear, extreme_fibre=SIDE / 2)


@pytest.fixture(scope="module")
def beam_series():
    """Tip deflection, a bending stress away from the ends and the peak stress on meshes 1, 2 and 4 deep."""
    levels = (1, 2, 4)
    solved = [cantilever(k) for k in levels]
    rows = [cantilever_values(mesh, result.steps[0]) for mesh, _, result in solved]
    sizes = [SIDE / k for k in levels]
    beam = beam_theory()
    fibre = float(beam.fields["bending_stress"](np.array([LENGTH / 2]), np.array([SIDE / 2]))[0])
    return {"tip": series("displacement", [r["tip"] for r in rows], sizes, beam.values["tip_deflection"]),
            "fibre": series("stress", [r["fibre"] for r in rows], sizes, fibre),
            "peak": series("stress", [r["peak"] for r in rows], sizes), "finest": solved[-1]}


# ----------------------------------------------------------------------------- smooth manufactured problem
def smooth_field():
    """A smooth displacement field on the unit cube that vanishes on x = 0 (a quarter wave across the cube)."""
    return mms.elastic_field(mms.vanishing_on_faces(mms.trigonometric_displacement(wavelength=4.0), ["x0"]), STEEL)


def smooth_study() -> StudySpec:
    return static_study("manufactured", [Fixed(faces=faces("x0"))], [])


def solve_smooth(field, n: int, *, rule_points: int = 4):
    """Solve the manufactured problem on n elements a side: clamped on x = 0, exact tractions elsewhere."""
    mesh = box_mesh((1.0, 1.0, 1.0), (n, n, n))
    loaded = [BOX_FACES[name] for name in ("x1", "y0", "y1", "z0", "z1")]
    load = mms.body_force_vector(mesh, field) + mms.traction_vector(mesh, loaded, field)
    return (mesh, *solve_with_load(mesh, smooth_study(), load, rule_points=rule_points))


def smooth(levels) -> dict:
    """Displacement and stress at the centre of the free end and of the cube, and the peak stress."""
    field = smooth_field()
    end, centre = np.array([[1.0, 0.5, 0.5]]), np.array([[0.5, 0.5, 0.5]])
    rows, solved = [], []
    for n in levels:
        mesh, u, stress, step = solve_smooth(field, n)
        a, b = node_at(mesh, end[0]), node_at(mesh, centre[0])
        rows.append((float(np.linalg.norm(u[a])), float(stress[a, 2]), float(von_mises(stress).max()),
                     float(np.linalg.norm(u[b])), float(stress[b, 0])))
        solved.append((mesh, u, step))
    sizes = [1.0 / n for n in levels]
    axis = np.linspace(0.0, 1.0, 81)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    return {"u": series("displacement", [r[0] for r in rows], sizes, float(np.linalg.norm(field.displacement(end)[0]))),
            "szz": series("stress", [r[1] for r in rows], sizes, float(field.stress(end)[0, 2])),
            "peak": series("stress", [r[2] for r in rows], sizes, float(von_mises(field.stress(grid)).max())),
            "u centre": series("displacement", [r[3] for r in rows], sizes, float(np.linalg.norm(field.displacement(centre)[0]))),
            "sxx centre": series("stress", [r[4] for r in rows], sizes, float(field.stress(centre)[0, 0])),
            "field": field, "solved": solved}


@pytest.fixture(scope="module")
def smooth_series():
    return smooth((2, 4, 8))


# ----------------------------------------------------------------------------- the band against the exact answer
def exact_answers(bar, slab, ring_, plate_, beam, field) -> dict[str, Series]:
    """Every series that has an exact answer, by problem and quantity."""
    table = {f"bar: {k}": s for k, s in bar.items()} | {f"slab: {k}": s for k, s in slab.items()}
    table |= {f"cylinder: {k}": s for k, s in ring_.items() if isinstance(s, Series)}
    table |= {f"plate: {k}": s for k, s in plate_.items() if isinstance(s, Series)}
    table["cantilever: bending stress"] = beam["fibre"]  # the tip is compared with beam theory, another model
    return table | {f"smooth: {k}": s for k, s in field.items() if isinstance(s, Series)}


def test_every_band_of_a_mesh_series_holds_the_exact_answer(bar_series, slab_series, lame_series, kirsch_series,
                                                             beam_series, smooth_series):
    table = exact_answers(bar_series, slab_series, lame_series, kirsch_series, beam_series, smooth_series)
    assert len(table) == 20
    no_band = [name for name, s in table.items() if s.band.band is None]
    assert no_band == ["plate: stress at hole top"]  # its changes grow on these meshes: no band is the answer
    given = {name: s for name, s in table.items() if s.band.band is not None}
    assert [name for name, s in given.items() if not s.holds] == []  # 19 of 19
    # no band is wider than it has to be by more than the least-squares part asks for
    real = {name: s.margin for name, s in given.items() if s.band.convergence != "converged"}
    assert min(real.values()) == pytest.approx(1.21, abs=0.05) and min(real, key=real.get) == "smooth: peak"
    assert sorted(real.values())[len(real) // 2] == pytest.approx(4.45, abs=0.4)  # the median band: 4 times the error
    # the grid convergence index alone, which was the whole rule before, misses one of them
    index_alone = {name: s.band.parts["grid_convergence_index"] for name, s in given.items() if s.band.parts}
    assert [name for name, gci in index_alone.items() if gci < table[name].true_error] == ["smooth: peak"]


def test_two_meshes_give_a_wider_band_that_can_still_miss(bar_series, slab_series, lame_series, kirsch_series,
                                                           beam_series, smooth_series):
    table = exact_answers(bar_series, slab_series, lame_series, kirsch_series, beam_series, smooth_series)
    pairs = {name: s.pair() for name, s in table.items()}
    assert all(p.band.method == "gci_two_mesh" and p.band.band is not None for p in pairs.values())
    # order 1 and safety factor 3: one miss in 20, the peak whose node changes kind between meshes
    assert [name for name, p in pairs.items() if not p.holds] == ["smooth: peak"]
    assert pairs["smooth: peak"].margin == pytest.approx(0.71, abs=0.03)
    assert all(s.pair(coarse=True).holds for s in table.values())  # the two coarsest meshes: all 20 held
    # at the element's order, the rule before, that band is a quarter of the error, and the coarse pairs miss two more
    formal = GateDefaults(two_mesh_order=3.0)
    assert [name for name, s in table.items() if not s.pair(formal).holds] == ["smooth: peak"]
    assert table["smooth: peak"].pair(formal).margin == pytest.approx(0.24, abs=0.03)
    assert [name for name, s in table.items() if not s.pair(formal, coarse=True).holds] == [
        "cylinder: bore displacement", "plate: stress at hole top"]


# ----------------------------------------------------------------------------- thick cylinder: curved meshes
def test_cylinder_bands_hold_the_lame_solution_on_curved_meshes(lame_series):
    u, mid, bore, peak = (lame_series[k] for k in ("bore displacement", "hoop stress mid-wall", "hoop stress at bore",
                                                    "peak von Mises"))
    assert peak.reference == pytest.approx(115.66e6, rel=1e-4) and peak.values == pytest.approx((118.15e6, 116.29e6, 115.82e6), rel=1e-4)
    # the peak converges with the element's order: safety factor 1.25, and the least-squares part sets the band
    assert peak.band.asymptotic is True and peak.band.observed_order == pytest.approx(1.96, abs=0.05)
    assert peak.band.band == pytest.approx(0.0040, abs=0.0003) and peak.true_error == pytest.approx(0.00134, abs=0.0001)
    assert peak.band.parts["grid_convergence_index"] == pytest.approx(0.0018, abs=0.0002)  # 1.3 times the true error
    # the bore displacement converges slowly on these meshes (order 0.88, formal 3): the band uses the slow order
    assert u.band.observed_order == pytest.approx(0.88, abs=0.05) and u.band.order_used == u.band.observed_order
    assert u.band.safety_factor == 3.0 and u.holds and u.margin == pytest.approx(19.4, abs=1.5)
    # an order above the formal one is not believed
    assert mid.band.observed_order == pytest.approx(3.3, abs=0.1) and mid.band.order_used == 2.0 and mid.holds
    assert bore.band.band == pytest.approx(0.0192, abs=0.001) and bore.margin == pytest.approx(6.7, abs=0.5)


def test_cylinder_card_raises_no_false_alarm_on_a_coarse_curved_mesh(lame_series):
    """The bore meets the symmetry planes at a right angle; flat facets of a coarse mesh would say 101 degrees."""
    mesh = mapped((2, 4, 1), ring)
    assert not singular.singular_edges(mesh, lame_study()).node_codes()
    card = card_of(mesh, lame_study(), solve_static(mesh, lame_study()))
    peak = by_name(card)["stress_peak"]
    assert peak.status == "pass" and "is resolved" in peak.message and card.status != "fail"
    assert card.error_band["stress"] == pytest.approx(0.066, abs=0.003)  # one coarse mesh: 6.6 percent
    true = abs(peak.details["peak"] - lame_series["peak von Mises"].reference) / peak.details["peak"]
    assert true == pytest.approx(0.021, abs=0.002) and true < card.error_band["stress"]


def test_cylinder_card_with_a_mesh_series_passes_with_both_bands(lame_series):
    mesh = mapped((8, 16, 4), ring)
    card = card_of(mesh, lame_study(), solve_static(mesh, lame_study()),
                   bands=[lame_series["peak von Mises"].band, lame_series["bore displacement"].band])
    text = card_text(card)
    assert card.status == "pass" and "Status: PASS. Passed 9 of 9 checks at accurate fidelity" in text
    assert by_name(card)["symmetry"].status == "pass"  # the ninth: the slice is the same on both sides of its middle plane
    # the card takes the larger of the series band and the one-mesh estimate, for each quantity
    assert card.error_band["stress"] == pytest.approx(lame_series["peak von Mises"].band.band)
    assert card.error_band["displacement"] == pytest.approx(0.0035, abs=0.0002)  # the estimate; the series gives 0.15 percent
    assert card.error_band["displacement"] > lame_series["bore displacement"].band.band
    assert "3 times that distance plus the scatter and the misfit at the finest mesh is 0.4 percent, which sets the band" in text
    assert lame_series["peak von Mises"].true_error < card.error_band["stress"]
    assert lame_series["bore displacement"].true_error < card.error_band["displacement"]


@pytest.mark.slow
def test_cylinder_bands_hold_on_finer_curved_meshes():
    fine = lame((2, 4, 8))  # 36,465 nodes on the finest
    table = {k: s for k, s in fine.items() if isinstance(s, Series)}
    assert all(s.holds for s in table.values()) and all(s.pair().holds for s in table.values())
    assert {k: round(s.margin, 1) for k, s in table.items()} == pytest.approx(
        {"bore displacement": 3.4, "hoop stress mid-wall": 10.2, "hoop stress at bore": 3.6, "peak von Mises": 3.2}, abs=0.3)
    assert fine["peak von Mises"].band.band == pytest.approx(0.00106, abs=0.0001)  # 0.11 percent; true error 0.033 percent


# ----------------------------------------------------------------------------- plate with a hole
def test_plate_bands_hold_the_kirsch_solution_on_curved_meshes(kirsch_series):
    u, away, peak = (kirsch_series[k] for k in ("hole displacement", "stress away from hole", "peak von Mises"))
    assert peak.reference == pytest.approx(266.65e6, rel=1e-4) and peak.values == pytest.approx((275.02e6, 269.18e6, 267.35e6), rel=1e-4)
    assert peak.band.observed_order == pytest.approx(1.68, abs=0.05) and peak.band.safety_factor == 3.0
    assert peak.band.band == pytest.approx(0.0093, abs=0.0005) and peak.true_error == pytest.approx(0.00264, abs=0.0002)
    assert u.band.band == pytest.approx(0.00124, abs=0.0001) and u.margin == pytest.approx(4.1, abs=0.4)
    assert away.band.band == pytest.approx(0.0050, abs=0.0004) and away.margin == pytest.approx(3.8, abs=0.4)


def test_plate_stress_at_the_hole_gets_no_band_while_its_changes_grow(kirsch_series):
    top = kirsch_series["stress at hole top"]
    assert top.reference == pytest.approx(3.0 * TENSION)  # the stress concentration factor of a round hole
    assert top.values == pytest.approx((302.70e6, 301.61e6, 300.43e6), rel=1e-4)
    steps = np.abs(np.diff(top.values))
    assert steps[1] > steps[0]  # 1.09 then 1.18 MPa: the value is still accelerating towards 300
    assert top.band.convergence == "divergent" and top.band.band is None
    assert top.band.method_text == ("unknown: the value does not settle as the mesh is refined (it moved by 0.36 percent, "
                                    "then by 0.39 percent, with each refinement)")
    assert top.true_error == pytest.approx(0.0014, abs=0.0002)  # the value is good; the series cannot show it


def test_plate_peak_is_not_taken_for_a_singularity(kirsch_series):
    for (mesh, step), exact in zip(kirsch_series["solved"], (0.031, 0.0095, 0.0026), strict=True):
        found = peak_stress_evidence(mesh, MATERIALS, step, kirsch_study())
        assert found.singular == "" and [c.status for c in found.checks("accurate")] == ["pass"]
        true = abs(found.peak - kirsch_series["peak von Mises"].reference) / found.peak
        stress, displacement = found.bands()
        assert true == pytest.approx(exact, rel=0.1) and true < stress.band  # one mesh: 5.9, 1.3 and 0.33 percent
        assert displacement.band >= found.relative_error / 0.73 - 1e-12


@pytest.mark.slow
def test_plate_bands_hold_on_finer_curved_meshes():
    fine = kirsch((2, 4, 8))  # 71,825 nodes on the finest
    table = {k: s for k, s in fine.items() if isinstance(s, Series)}
    assert all(s.band.convergence == "monotonic" and s.holds for s in table.values())  # the hole-top stress has settled
    assert all(s.pair().holds for s in table.values())
    assert {k: round(s.margin, 1) for k, s in table.items()} == pytest.approx(
        {"hole displacement": 3.8, "stress away from hole": 4.0, "stress at hole top": 2.6, "peak von Mises": 2.5}, abs=0.3)


# ----------------------------------------------------------------------------- cantilever
def test_cantilever_tip_deflection_band_is_about_the_mesh_not_about_beam_theory(beam_series):
    tip = beam_series["tip"]
    band = tip.band
    assert band.convergence == "monotonic" and band.n_meshes == 3
    assert band.observed_order == pytest.approx(2.13, abs=0.05)  # below the formal 3: the clamped end is singular
    assert band.asymptotic is False and band.safety_factor == 3.0
    assert band.band == pytest.approx(0.0027, abs=0.0003)
    assert band.parts["least_squares"] == pytest.approx(0.0026, abs=0.0003)  # both parts agree here
    # Beam theory is 0.80 percent away, outside the 0.27 percent band. The band is about mesh error in the
    # clamped three-dimensional body; beam theory is another model (it lets the root contract sideways).
    assert tip.true_error == pytest.approx(0.0080, abs=0.0005) and not tip.holds
    # the series heads for a value 0.70 percent stiffer than beam theory and stops short of it
    assert abs(tip.values[-1]) < abs(band.extrapolated) < abs(tip.reference)
    assert abs(band.extrapolated - tip.reference) / abs(tip.reference) == pytest.approx(0.0070, abs=0.0005)


@pytest.mark.slow
def test_cantilever_tip_deflection_band_holds_a_finer_mesh(beam_series):
    tip = beam_series["tip"]
    mesh = box_mesh((LENGTH, SIDE, SIDE), (60, 6, 6))  # 12,960 elements; the series stopped at 3,840
    load = assemble_loads(mesh, cantilever_study(), MATERIALS)
    finer = cantilever_values(mesh, solve_with_load(mesh, cantilever_study(), load)[2])["tip"]
    assert abs(finer - tip.values[-1]) / abs(tip.values[-1]) == pytest.approx(0.00062, abs=0.0001)
    assert abs(finer - tip.values[-1]) <= tip.band.band * abs(tip.values[-1])  # 0.06 percent inside a 0.27 percent band


def test_cantilever_bending_stress_band_holds_beam_theory(beam_series):
    fibre = beam_series["fibre"]
    band = fibre.band
    assert fibre.reference == pytest.approx(3.0e6)  # M c / I half way along, exact away from the ends
    assert band.convergence == "monotonic" and band.observed_order == pytest.approx(1.52, abs=0.05)
    assert band.asymptotic is False and band.safety_factor == 3.0
    assert band.band == pytest.approx(0.0098, abs=0.001)
    assert fibre.true_error == pytest.approx(0.0021, abs=0.0003) and fibre.holds  # held with a margin of 4.6


def test_cantilever_peak_stress_series_looks_convergent_and_the_card_still_gives_no_band(beam_series):
    peak = beam_series["peak"]
    band = peak.band
    # 5.37, 5.98, 6.27 MPa: each refinement changes the peak less, so three meshes alone call it convergent
    assert np.all(np.diff(peak.values) > 0) and band.convergence == "monotonic"
    assert band.observed_order == pytest.approx(1.07, abs=0.05) and band.band == pytest.approx(0.126, abs=0.01)
    # ... but the peak is on the rim of the clamped face, where the stress has no converged value: a warning,
    # the stress band removed, and the advice to read the stress away from the support
    mesh, study, result = beam_series["finest"]
    card = card_of(mesh, study, result, bands=[band, beam_series["tip"].band])
    text = card_text(card)
    assert card.status == "warn" and card.error_band["stress"] is None
    assert by_name(card)["stress_peak"].status == "warn" and by_name(card)["stress_peak"].details["singular_kind"] == "support"
    assert card.error_band_method["stress"] == ("unknown: the peak stress sits at the rim of a support (edge of a fixed "
                                                "support), where no mesh gives a converged value")
    assert "Not used: stress within about 13 percent (3-mesh convergence study)" in text
    assert "Read the stress away from the support: an ideal support is stiffer than any real one." in text
    assert "add a fillet" not in text
    # the displacement band of the series is kept: the larger of the series and the one-mesh estimate
    assert card.error_band["displacement"] >= beam_series["tip"].band.band


# ----------------------------------------------------------------------------- smooth manufactured problem
def test_smooth_problem_displacement_shows_the_formal_order_and_the_band_holds(smooth_series):
    u = smooth_series["u"]
    band = u.band
    assert band.convergence == "monotonic" and band.observed_order == pytest.approx(3.04, abs=0.1)  # formal 3
    assert band.asymptotic is True and band.safety_factor == 1.25
    assert u.true_error == pytest.approx(2.4e-4, rel=0.1) and u.holds
    # the grid convergence index alone is the safety factor and little more (1.33 times the true error) ...
    assert band.parts["grid_convergence_index"] / u.true_error == pytest.approx(1.33, abs=0.1)
    # ... and the band is the least-squares part: 3 times the distance to the fitted converged value (3.83)
    assert band.band == band.parts["least_squares"] and u.margin == pytest.approx(3.83, abs=0.3)


def test_smooth_problem_point_stress_band_holds_with_a_wide_margin(smooth_series):
    szz = smooth_series["szz"]
    band = szz.band
    assert band.convergence == "monotonic" and band.observed_order == pytest.approx(2.60, abs=0.1)  # formal 2
    # an order above the formal one is not believed: the band uses the formal order and the cautious factor
    assert band.asymptotic is False and band.order_used == 2.0 and band.safety_factor == 3.0
    assert szz.true_error == pytest.approx(0.0041, abs=0.0005) and szz.holds
    assert band.parts["grid_convergence_index"] / szz.true_error == pytest.approx(8.0, abs=1.0)
    assert szz.margin == pytest.approx(20.2, abs=2.0)  # the coarsest mesh is 24 percent off and widens the fit
    centre = smooth_series["sxx centre"]
    assert centre.band.observed_order == pytest.approx(1.50, abs=0.1) and centre.margin == pytest.approx(4.5, abs=0.5)


def test_smooth_problem_peak_stress_series_is_measured(smooth_series):
    peak = smooth_series["peak"]
    band = peak.band
    assert peak.reference == pytest.approx(688.5e6, rel=1e-3)  # the exact field's peak von Mises stress
    assert peak.values == pytest.approx((701.8e6, 693.2e6, 692.3e6), rel=1e-3)
    assert band.convergence == "monotonic" and band.observed_order == pytest.approx(3.25, abs=0.1)
    assert band.asymptotic is False and band.order_used == 2.0 and band.safety_factor == 3.0
    assert peak.true_error == pytest.approx(0.0055, abs=0.0005)
    # The peak sits on a boundary node whose kind changes between meshes (mid-edge on 4 a side, corner on 8),
    # so the three values do not follow one power law: the last change is small by accident and the index
    # alone is 0.13 percent, 4.3 times too small.
    assert band.parts["grid_convergence_index"] == pytest.approx(0.0013, abs=0.0002)
    assert peak.true_error / band.parts["grid_convergence_index"] == pytest.approx(4.3, abs=0.4)


def test_smooth_problem_peak_stress_band_holds_the_exact_peak(smooth_series):
    """Was a strict xfail: the index alone understated the error 4.3 times. The least-squares part holds it."""
    peak = smooth_series["peak"]
    assert peak.holds and peak.band.band == peak.band.parts["least_squares"] == pytest.approx(0.0067, abs=0.0005)
    assert peak.margin == pytest.approx(1.21, abs=0.08)  # the narrowest margin of all measured series
    assert "which sets the band" in peak.band.detail and "least-squares fit" in peak.band.detail


@pytest.mark.slow
def test_smooth_problem_peak_gets_no_band_on_finer_meshes_and_the_others_hold():
    fine = smooth((4, 8, 16))  # 35,937 nodes on the finest
    peak = fine["peak"]
    assert peak.values == pytest.approx((693.2e6, 692.3e6, 689.6e6), rel=1e-3)  # the change grows from 0.9 to 2.7 MPa
    assert peak.band.convergence == "divergent" and peak.band.band is None and peak.true_error == pytest.approx(0.0016, abs=0.0002)
    assert peak.pair().holds  # the last two meshes alone: 1.2 percent
    others = {k: s for k, s in fine.items() if isinstance(s, Series) and k != "peak"}
    assert all(s.holds for s in others.values())
    assert {k: round(s.margin, 1) for k, s in others.items()} == pytest.approx(
        {"u": 5.1, "szz": 61.3, "u centre": 58.0, "sxx centre": 2.7}, rel=0.1)


# ----------------------------------------------------------------------------- one mesh: the error estimate
@pytest.mark.parametrize("rule_points", [4, 15])
def test_one_mesh_estimate_is_no_more_than_a_third_low_at_either_integration_rule(smooth_series, rule_points):
    """The band divides the estimate by 0.73. Measured effectivity: 1.10, 1.02, 1.00 at 4 points; 0.93, 0.97, 0.98 at 15."""
    field = smooth_series["field"]
    measured = []
    for n in (2, 4, 8):
        mesh, u, _, step = solve_smooth(field, n, rule_points=rule_points)
        found = peak_stress_evidence(mesh, MATERIALS, step, smooth_study())
        measured.append(found.relative_error / float(mms.energy_error(mesh, u, field, relative=True)))
    expected = {4: (1.097, 1.022, 0.996), 15: (0.931, 0.967, 0.980)}[rule_points]
    assert measured == pytest.approx(expected, abs=0.01)
    low, high = DEFAULTS.estimator_effectivity
    assert low < min(measured) and max(measured) < high + 0.05  # the 4-point value on 48 elements is 1.10


@pytest.mark.parametrize("rule_points", [4, 15])
def test_one_mesh_bands_hold_the_peak_stress_and_the_displacement(lame_series, kirsch_series, smooth_series, rule_points):
    field = smooth_series["field"]
    cases = []
    for k in (1, 2, 4):
        mesh = mapped((2 * k, 4 * k, k), ring)
        u, _, step = solve_with_load(mesh, lame_study(), assemble_loads(mesh, lame_study(), MATERIALS), rule_points=rule_points)
        n = node_at(mesh, (BORE * math.cos(math.pi / 4), BORE * math.cos(math.pi / 4), WALL_DEPTH / 2))
        cases.append((f"cylinder {k}", mesh, step, lame_study(), lame_series["peak von Mises"].reference,
                      math.hypot(u[n, 0], u[n, 1]), lame_series["bore displacement"].reference))
    for n in (4, 8):
        mesh, u, _, step = solve_smooth(field, n, rule_points=rule_points)
        cases.append((f"smooth {n}", mesh, step, smooth_study(), smooth_series["peak"].reference,
                      float(np.linalg.norm(u[node_at(mesh, (1.0, 0.5, 0.5))])), smooth_series["u"].reference))
    margins = {}
    for name, mesh, step, study, peak_exact, moved, moved_exact in cases:
        found = peak_stress_evidence(mesh, MATERIALS, step, study)
        stress, displacement = found.bands()
        assert stress.method == displacement.method == "estimator" and found.singular == "", name
        peak_error = abs(found.peak - peak_exact) / found.peak
        assert peak_error <= stress.band and abs(moved - moved_exact) / abs(moved) <= displacement.band, name
        margins[name] = stress.band / peak_error
    assert min(margins.values()) > 1.4 and min(margins, key=margins.get) == "smooth 8"  # 0.82 against 0.55 percent
    assert max(margins.values()) < 6.0


def test_one_mesh_stress_band_is_the_band_of_the_peak_not_of_every_point(smooth_series):
    """Where the stress is small against the peak, its own relative error can be several times the band."""
    mesh, _, step = smooth_series["solved"][1]  # 4 elements a side
    stress, _ = peak_stress_evidence(mesh, MATERIALS, step, smooth_study()).bands()
    centre = float(step.node_fields["stress"][node_at(mesh, (0.5, 0.5, 0.5)), 0])
    true = abs(centre - smooth_series["sxx centre"].reference) / abs(centre)
    assert stress.band == pytest.approx(0.032, abs=0.002) and true == pytest.approx(0.049, abs=0.003) and true > stress.band
    assert "It is the band of the peak stress" in stress.detail
