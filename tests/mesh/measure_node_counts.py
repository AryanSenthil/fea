"""Measure how many nodes Gmsh really makes, against ``expected_nodes`` and the two constants of ``uniform_nodes``.

The constants in ``fea/mesh/recipes.py`` (NODES_PER_VOLUME, NODES_PER_AREA, TRIS_PER_AREA, EDGE_ROUNDING) and the range in
``fea/commands/_meshio.py`` (ESTIMATE_RANGE) were fitted to some 700 meshes by scripts that are not in this repository. This
one measures the same thing on the parts of the fixture catalogue. Run it from the project folder after an upgrade of Gmsh:

    python tests/mesh/measure_node_counts.py                      every good part, five sizes, a few minutes
    python tests/mesh/measure_node_counts.py l_bracket --sizes 0.02 0.1

It changes nothing. It prints one line per mesh, the span of estimate / real count, and the two constants of
``uniform_nodes`` that fit the meshes finer than half their walls. When the span leaves ESTIMATE_RANGE, correct the constants.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
#: Element sizes as a share of the part's diagonal, and the most nodes a mesh of this measurement may be expected to have.
SIZES, MOST_NODES = (0.02, 0.05, 0.1, 0.3, 1.0), 300_000
#: The two-constant formula holds for elements well below the walls: at most this share of 2 x volume / surface.
BELOW_WALL = 0.5


@dataclass(frozen=True)
class Count:
    part: str
    share: float
    size: float  # m
    volume: float  # m^3
    area: float  # m^2
    expected: float
    nodes: int

    @property
    def ratio(self) -> float:
        return self.expected / self.nodes


def count(model, share: float, most: float = MOST_NODES) -> Count | None:
    """Mesh a part at one size without refinement around circles; None when more than ``most`` nodes are expected."""
    from fea.core.study import MeshRecipe
    from fea.mesh.generate import generate_mesh
    from fea.mesh.recipes import expected_nodes, resolve_recipe

    size = share * sum((b - a) ** 2 for a, b in zip(model.bbox[:3], model.bbox[3:], strict=True)) ** 0.5
    recipe = MeshRecipe(fidelity="custom", size=size, elements_per_circle=0, curved=False)
    expected = expected_nodes(model, resolve_recipe(model, recipe))
    if expected > most:
        return None
    return Count(model.name, share, size, sum(b.volume for b in model.bodies), sum(f.area for f in model.faces), expected, generate_mesh(model, recipe).n_nodes)


def fit(counts: list[Count]) -> tuple[float, float] | None:
    """``a`` and ``b`` of nodes = a V/h^3 + b A/h^2 with the least relative error; None with fewer than two fine meshes."""
    import numpy as np

    fine = [c for c in counts if c.size <= BELOW_WALL * 2.0 * c.volume / c.area]
    if len(fine) < 2:
        return None
    rows = np.array([[c.volume / c.size**3 / c.nodes, c.area / c.size**2 / c.nodes] for c in fine])
    a, b = np.linalg.lstsq(rows, np.ones(len(fine)), rcond=None)[0]
    return float(a), float(b)


def main(argv: list[str] | None = None) -> int:
    from fea.commands._meshio import ESTIMATE_RANGE
    from fea.core.workspace import Workspace
    from fea.geometry.fixtures import build, catalog
    from fea.geometry.store import import_step
    from fea.mesh.recipes import NODES_PER_AREA, NODES_PER_VOLUME

    good = [name for name, spec in catalog().items() if spec.kind == "good"]
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("parts", nargs="*", metavar="part", help=f"parts of the catalogue; default: {', '.join(good)}")
    parser.add_argument("--sizes", nargs="+", type=float, default=SIZES, help="shares of the diagonal")
    args = parser.parse_args(argv)
    counts = []
    with tempfile.TemporaryDirectory(prefix="fea-node-counts-", ignore_cleanup_errors=True) as folder:
        ws = Workspace(Path(folder) / "ws").ensure()
        for name in args.parts or good:
            model = import_step(build(name, Path(folder)).step_path, ws)
            for share in args.sizes:
                c = count(model, share)
                if c is None:
                    print(f"{name:24} {share:6g}  left out: more than {MOST_NODES:,} nodes expected")
                    continue
                counts.append(c)
                print(f"{name:24} {share:6g}  {c.nodes:9,} nodes, estimate / real {c.ratio:.2f}", flush=True)
    if not counts:
        return 1
    lo, hi = min(c.ratio for c in counts), max(c.ratio for c in counts)
    inside = ESTIMATE_RANGE[0] <= lo and hi <= ESTIMATE_RANGE[1]
    print(f"estimate / real: {lo:.2f} to {hi:.2f}; ESTIMATE_RANGE says {ESTIMATE_RANGE[0]:g} to {ESTIMATE_RANGE[1]:g}")
    if found := fit(counts):
        print(f"fitted: {found[0]:.2f} per V/h^3 and {found[1]:.2f} per A/h^2; the constants are {NODES_PER_VOLUME} and {NODES_PER_AREA}")
    return 0 if inside else 1


if __name__ == "__main__":
    sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE)]
    sys.exit(main())
