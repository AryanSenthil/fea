"""Synthetic CAD models for the cooling tests: no CAD kernel needed."""

import math

from fea.core.geometry import BodyInfo, FaceInfo, GateReport, GeometryModel


def model_of(faces: list[FaceInfo], volume: float = 1.0) -> GeometryModel:
    boxes = [f.bbox for f in faces]
    bbox = tuple([min(b[i] for b in boxes) for i in range(3)] + [max(b[i] for b in boxes) for i in range(3, 6)])
    body = BodyInfo(id=1, volume=volume, centroid=(0, 0, 0), bbox=bbox, face_ids=[f.id for f in faces])
    return GeometryModel(id="synthetic", name="synthetic", source_path="", source_sha256="", length_unit="m", unit_scale_to_m=1.0,
                         bodies=[body], faces=faces, gate=GateReport(passed=True, checks=[]), brep_path="", bbox=bbox)


def box_model(lx: float, ly: float, lz: float) -> GeometryModel:
    """A box with its corner at the origin; faces 1..6 are x0, x1, y0, y1, z0, z1, as in ``fea.core.testing.box_mesh``."""
    size = (lx, ly, lz)
    faces = []
    for axis in range(3):
        for side in range(2):
            low, high = [0.0] * 3, list(size)
            low[axis] = high[axis] = side * size[axis]
            normal = [0.0] * 3
            normal[axis] = 2.0 * side - 1.0
            faces.append(FaceInfo(id=2 * axis + side + 1, body=1, surface_type="plane", area=lx * ly * lz / size[axis],
                                  centroid=tuple((a + b) / 2 for a, b in zip(low, high, strict=True)), bbox=(*low, *high),
                                  normal=tuple(normal), n_edges=4))
    return model_of(faces, lx * ly * lz)


def cylinder_face(fid: int, radius: float, length: float, axis: int = 2, *, share: float = 1.0, is_hole: bool = False) -> FaceInfo:
    """A cylindrical face about a coordinate axis; ``share`` of the circle around +x (or +y about x)."""
    direction = [0.0] * 3
    direction[axis] = 1.0
    low, high = [-radius] * 3, [radius] * 3
    low[axis], high[axis] = 0.0, length
    centroid = [0.0] * 3
    centroid[axis] = length / 2
    if share < 1.0:
        half = math.pi * share
        centroid[(axis + 1) % 3] = radius * math.sin(half) / half
    return FaceInfo(id=fid, body=1, surface_type="cylinder", area=2 * math.pi * radius * length * share, centroid=tuple(centroid),
                    bbox=(*low, *high), axis_origin=(0, 0, 0), axis_direction=tuple(direction), radius=radius, is_hole=is_hole)
