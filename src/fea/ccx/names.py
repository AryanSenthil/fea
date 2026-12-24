"""Names used in every CalculiX deck, so the model writer and the step writers agree.

CalculiX node and element numbers are the mesh indices plus one.
"""

ALL_NODES = "NALL"
ALL_ELEMENTS = "EALL"
#: Node sets the study runner (``fea.ccx.solve``) adds to a deck for its reaction prints: every node a support
#: holds, and every node a fixed temperature holds.
SUPPORT_NODES = "NSUPPORT"
FIXED_TEMPERATURE_NODES = "NFIXEDT"


def face_node_set(face_id: int) -> str:
    """Node set of every node on a CAD face."""
    return f"NF{face_id}"


def face_surface(face_id: int) -> str:
    """Element-face surface of a CAD face (``*SURFACE, TYPE=ELEMENT``)."""
    return f"SF{face_id}"


def body_element_set(body_id: int) -> str:
    return f"EB{body_id}"


def material_name(index: int) -> str:
    """Name of the ``index``-th material assignment (0-based) in the study."""
    return f"MAT{index + 1}"
