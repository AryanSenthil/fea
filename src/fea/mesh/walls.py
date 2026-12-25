"""How many elements go through a wall, and how large they may be: the one table that every module of meshing reads.

There are two rows, and they differ. A recipe puts ``RECIPE_ELEMENTS`` through a wall by itself; ``mesh.thickness`` and
``mesh.plan`` suggest ``SUGGESTED_ELEMENTS``. The quick recipe takes one element where two are suggested, because it is for a
first look. Whether that stays so is the owner's choice, and it is made here. Another number in ``RECIPE_ELEMENTS`` or
``RECIPE_DIVISIONS`` gives other meshes, and so other mesh ids, for the same recipe.

This module imports nothing, so that the short commands can read it.
"""

from __future__ import annotations

#: Elements through the wall that a recipe takes when it gives no number of its own.
RECIPE_ELEMENTS: dict[str, int] = {"quick": 1, "accurate": 3}
#: Elements through the thinnest wall that the answers about wall thickness suggest.
SUGGESTED_ELEMENTS: dict[str, int] = {"quick": 2, "accurate": 3}
#: Fewer elements than this bend a wall badly: such a wall is listed as thin, and a size given alone is held against it.
FEWEST_ELEMENTS = 2
#: Without a wall that asks for less, the element size is the diagonal of the part divided by this, in a recipe and in a suggestion.
RECIPE_DIVISIONS: dict[str, float] = {"quick": 25.0, "accurate": 60.0}
SUGGESTED_DIVISIONS: dict[str, float] = {"quick": 20.0, "accurate": 30.0}
