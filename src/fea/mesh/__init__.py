"""The meshing engine: a recipe, a TET10 mesh from Gmsh or fTetWild, its quality report and wall thickness.

Names load on first use, so importing the package loads neither Gmsh nor NumPy. Gmsh and OpenCascade must never
be loaded in one process: meshing runs in worker processes (``gmsh_worker``, ``tetwild_worker``).
"""

from fea._lazy import lazy

__getattr__, __dir__, __all__ = lazy(__name__, {
    # recipes
    "FidelityDefaults": "recipes", "ResolvedRecipe": "recipes", "ResolvedRefinement": "recipes",
    "estimate_wall_thickness": "recipes", "resolve_recipe": "recipes",
    # making a mesh
    "generate_mesh": "generate", "mesh_id_for": "generate", "surface_measures": "generate", "to_contract": "generate",
    "generate_mesh_tetwild": "tetwild",
    # quality
    "BodyQuality": "quality", "ElementReport": "quality", "FaceQuality": "quality", "MeasureSummary": "quality",
    "MeshQuality": "quality", "QualityThresholds": "quality", "element_measures": "quality", "mesh_quality": "quality",
    "quality_checks": "quality",
    # the surface the mesh must follow
    "SurfaceLocator": "surface", "Tessellation": "surface", "enclosed_volume": "surface", "surface_checks": "surface",
    "tessellate": "surface", "tessellate_model": "surface", "winding_numbers": "surface",
    # wall thickness
    "ThicknessMap": "thickness", "suggest_element_size": "thickness", "surface_from_mesh": "thickness",
    "thickness_map": "thickness", "thin_region_report": "thickness", "wall_thickness_summary": "thickness",
})
