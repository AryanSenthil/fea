"""Pictures for the owner and for a vision model: results, faces, setups and meshes, each with a record of what it shows.

Names load on first use; importing this package loads neither VTK nor NumPy. Inside the engine service call the picture
functions through ``run_picture``, which draws in the render helper process (see ``fea.viz.helper``).
"""

from fea._lazy import lazy

__getattr__, __dir__, __all__ = lazy(__name__, {
    # results
    "render_field": "render", "render_views": "render", "render_vectors": "render", "render_mode_frames": "render",
    "render_step_frames": "render",
    # CAD faces, before and after meshing
    "render_faces": "faces", "render_face_sheet": "faces", "highlight_faces": "faces", "choose_views": "faces",
    # the setup of a study, and the mesh
    "render_setup": "setup", "render_mesh": "setup", "setup_summary": "setup",
    # what a picture shows
    "RenderInfo": "info", "FramesInfo": "info", "ViewInfo": "info", "LabelInfo": "info", "Camera": "info", "Extreme": "info",
    # numbers as text
    "format_value": "units", "format_quantity": "units", "format_vector": "units", "format_number": "units",
    "display_unit": "units", "DisplayUnit": "units",
    # drawing outside this process
    "run_picture": "helper", "RenderHelper": "helper", "close_helper": "helper",
})
