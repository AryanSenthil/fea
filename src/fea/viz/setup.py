"""Pictures and numbers of a study's setup (supports, loads, thermal conditions, contacts) and of its mesh.

``setup_summary`` computes every number once; ``render_setup`` draws the picture and writes its legend
from that summary, so the picture and the text never disagree. Every number shown passes through
``fea.viz.faces.format_quantity``.

Visual language (colours from the validated ``dataviz`` palette; patterns and tags carry identity too):
supports are blue (fixed, hatched ``///``), aqua (prescribed displacement, hatched ``\\\\``) and green
(frictionless, dotted); forces and pressures are red arrows (forces long, in their true direction; pressures
short, normal to the face, pointing into the body when positive); a moment is one red double-headed arrow along its axis
with a curved arrow around it that turns by the right-hand rule, standing on the loaded faces; gravity is one dark arrow
marked ``g``; a support on an edge is a row of aqua dots on the nodes of the edge;
fixed temperatures are magenta, heat inputs yellow, convection violet, radiation green; contact pairs are
outlined in white with a dark casing, dashed dark where hidden. A start velocity is one violet arrow beside the
part, a rigid wall near the part a hatched rectangle in its plane; general contact is a dark line that runs around the
outside of its bodies at a small distance, like a second skin. A supported or loaded face that the view does
not show is outlined with dashes in its colour, seen through the part, and its tag ends in an open dot, so no
condition goes missing. Arrow length follows the model size, never the magnitude, so small loads stay visible.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from fea.core.errors import InputError
from fea.core.materials import get_material
from fea.core.mesh import Mesh
from fea.core.study import STRUCTURAL_TYPES, THERMAL_TYPES, StudySpec, is_resolved
from fea.viz import card
from fea.viz.faces import (
    DEFAULT_SIZE,
    FONT_MIN_PX,
    INK,
    INK_SECONDARY,
    PANEL_RULE,
    PART_GREY,
    SUPERSAMPLE,
    SURFACE,
    SYMBOL_ID,
    TRIAD_INSET,
    Canvas,
    Frame,
    Placer,
    RenderInfo,
    Scene,
    TriShape,
    ViewInfo,
    ViewSpec,
    _cut,
    _draw_notes,
    _draw_title,
    _face_regions,
    _layout,
    _note_room,
    _rgb,
    blend,
    choose_views,
    describe_direction,
    draw_label,
    draw_triad,
    face_integrals,
    fit_camera,
    font_px,
    format_quantity,
    format_vector,
    label_box_size,
    mesh_surface,
    outline_mask,
    view_direction,
)

__all__ = ["format_quantity", "format_vector", "render_mesh", "render_setup", "setup_summary"]

# ------------------------------------------------------------------ defaults the owner may change
COLORS = {
    "fixed": "#257de0",
    "displacement": "#00b894",
    "frictionless": "#008a17",
    "force": "#ec4647",
    "pressure": "#ec4647",
    "gravity": INK,
    "temperature_change": INK_SECONDARY,
    "fixed_temperature": "#ee7fac",
    "heat_flow": "#f2a600",
    "heat_flux": "#f2a600",
    "internal_heat": "#f2a600",
    "convection": "#6a4ce2",
    "radiation": "#008a17",
    "contact": INK,
    "edge_displacement": "#00b894",
    "moment": "#ec4647",
    "temperature_linear": INK_SECONDARY,
    "temperature_result": INK_SECONDARY,
    "initial_velocity": "#6a4ce2",
    "rigid_wall": INK_SECONDARY,
    "general_contact": INK,
}
PATTERNS = {"fixed": "hatch", "displacement": "backhatch", "frictionless": "dots"}
#: How strongly a face takes its condition's colour; paler where arrows of the same colour stand on it.
TINT_ALPHA = {"fixed": 1.0, "displacement": 0.4, "frictionless": 1.0, "load": 0.25, "thermal": 0.8}
MARK_RING_PX = 7.0  # radius of the rings around the worst elements
FORCE_ARROW_LENGTH = 0.16  # fraction of the model size
PRESSURE_ARROW_LENGTH = 0.07
GRAVITY_ARROW_LENGTH = 0.22
DISPLACEMENT_ARROW_LENGTH = 0.09
MOMENT_AXIS_LENGTH = 0.18  # the double-headed arrow along the axis of a moment
MOMENT_RADIUS = 0.055  # of the curved arrow around that axis
MOMENT_TUBE = 0.0045  # half the thickness of the curved arrow
MOMENT_HEAD = 0.014  # half the width of its head
MOMENT_TURN_DEG = (-250.0, -30.0, 25.0)  # where the curved arrow starts, where its head starts and where it ends; 0 faces the viewer
CONTACT_SKIN_PX = (3.0, 5.0)  # the line of general contact lies between these distances from the outline of its bodies
VELOCITY_ARROW_LENGTH = 0.18
VELOCITY_ARROWS_MAX = 4  # start velocities with an arrow; more are in the legend only
WALL_NEAR = 1.5  # a rigid wall further than this from the middle of the part, in model sizes, is in the legend only
WALL_MARGIN = 0.08  # how far the drawn piece of a wall reaches past the part, as a fraction of the model size
WALL_HATCHES = 8
FORCE_ARROWS_MAX = 5  # per force load
PRESSURE_ARROWS_MAX = 12  # per pressure load
DISPLACEMENT_ARROWS_MAX = 3  # per prescribed displacement
ARROW_MIN_GAP = 0.05  # fraction of the model size: arrows on one load stand at least about this far apart
ARROW_SPREAD_STEPS = 8  # Lloyd iterations that move the arrows from the rim of a face into its interior
INTO_FACE_COSINE = -0.2  # direction . outward normal below this: the arrow pushes on the face, so its tip touches it
ONE_SIDED_FRACTION = 0.3  # |integral of n dA| / area above this: the faces have one overall outward direction
LEGEND_WIDTH_FRACTION = 0.31
RIGID_BODY_TOLERANCE = 1e-9  # eigenvalue of the support stiffness, relative to the largest, that counts as free
WORST_ELEMENTS = 10
AUTO_VIEW_SUPPORT_WEIGHT = 2.0  # view="auto": a supported face counts this much more than a loaded one
QUALITY_RAMP = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")  # light = better
MESH_EDGE = "#3a3a3a"
#: Element measures of ``fea.mesh.quality.element_measures`` a mesh picture can be coloured by: name in the legend, worse end.
QUALITY_MEASURES = {
    "scaled_jacobian_curved": ("Scaled Jacobian", "low"),
    "scaled_jacobian": ("Scaled Jacobian, corners", "low"),
    "jacobian_ratio_min": ("Jacobian ratio", "low"),
    "aspect_ratio": ("Aspect ratio", "high"),
    "dihedral_min_deg": ("Smallest dihedral angle, deg", "low"),
    "dihedral_max_deg": ("Largest dihedral angle, deg", "high"),
    "curvature_deviation": ("Curvature deviation", "high"),
}
QUALITY_MEASURE = "scaled_jacobian_curved"  # the measure the quality report ranks its worst elements by
QUALITY_UNBOUNDED = 1e29  # measures of flat elements are capped at 1e30 (``fea.mesh.quality.CAP``)
HIDDEN_DASH_PX = 5.0  # dash length of hidden outlines
OUTLINE_STEP_PX = 1.5  # outlines are tested for visibility at this spacing
WORST_MARK = "#ec4647"

_SUPPORT_KINDS = ("fixed", "displacement", "frictionless")
_FACE_LOAD_KINDS = ("force", "pressure", "moment")
_THERMAL_ORDER = ("fixed_temperature", "heat_flow", "heat_flux", "convection", "radiation")


# =================================================================================== summary
def _body_volumes(mesh: Mesh) -> dict[int, float]:
    """Volume of each body by TET10 quadrature."""
    from fea.fem.elemgeom import tet_geometry
    from fea.fem.shape import tet_rule

    pts, w = tet_rule(4)
    vol = np.zeros(mesh.n_tets)
    for k in range(0, mesh.n_tets, 100_000):
        sl = slice(k, k + 100_000)
        vol[sl] = tet_geometry(mesh.nodes, mesh.tets[sl], pts, w)[1].sum(axis=1)
    bodies = np.unique(mesh.tet_body)
    idx = np.searchsorted(bodies, mesh.tet_body)
    v = np.bincount(idx, weights=vol, minlength=len(bodies))
    return {int(b): float(v[i]) for i, b in enumerate(bodies)}


def _ids(sel) -> list[int]:
    return [int(i) for i in sel.ids]


def _faces_text(faces: list[int]) -> str:
    return ("face " if len(faces) == 1 else "faces ") + ", ".join(str(f) for f in faces)


def _bodies_of(sel, all_bodies: list[int]) -> list[int]:
    return all_bodies if sel.by == "all" else [int(b) for b in sel.ids]


def _node_normals(mesh: Mesh, faces: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Nodes on the faces and their area-weighted outward normals."""
    tri = mesh.face_tris(faces)
    a, n = mesh.tri_areas_normals(tri)
    nodes = mesh.tris[tri]
    uniq, inv = np.unique(nodes, return_inverse=True)
    acc = np.zeros((len(uniq), 3))
    np.add.at(acc, inv.reshape(nodes.shape), (a[:, None] * n)[:, None, :].repeat(6, axis=1))
    acc /= np.maximum(np.linalg.norm(acc, axis=1), 1e-300)[:, None]
    return uniq, acc


def _clusters(mesh: Mesh, study: StudySpec) -> list[np.ndarray]:
    """Node sets of parts that move together: tetrahedra sharing nodes, joined through contact pairs."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    t = mesh.tets[:, :4].astype(np.int64)
    rows = np.concatenate([t[:, 0], t[:, 0], t[:, 0]])
    cols = np.concatenate([t[:, 1], t[:, 2], t[:, 3]])
    links = []
    for c in study.contacts:
        a = mesh.face_nodes(_ids(c.faces_a))[0]
        b = mesh.face_nodes(_ids(c.faces_b))[0]
        links.append((a, b))
    if links:
        rows = np.concatenate([rows, [a for a, _ in links]])
        cols = np.concatenate([cols, [b for _, b in links]])
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(mesh.n_nodes, mesh.n_nodes))
    _, lab = connected_components(g, directed=False)
    corner = np.unique(t)
    out = []
    for comp in np.unique(lab[corner]):
        out.append(corner[lab[corner] == comp])
    return out


_MOTIONS = ("translation along X", "translation along Y", "translation along Z",
            "rotation about X", "rotation about Y", "rotation about Z")


def _edge_nodes(mesh: Mesh, support) -> np.ndarray:
    from fea.fem.constraints import support_edge_nodes

    return support_edge_nodes(mesh, support, "the support on an edge")


def _rigid_body(mesh: Mesh, study: StudySpec, center: np.ndarray, size: float) -> dict[str, Any]:
    """Rigid-body motions the supports leave free, per part (null space of the support constraints)."""
    rows_by_node: list[tuple[np.ndarray, np.ndarray]] = []  # (nodes, directions (n, 3))
    for s in study.supports:
        if s.kind == "edge_displacement":
            nodes = _edge_nodes(mesh, s)
            rows_by_node += [(nodes, np.broadcast_to(np.eye(3)[k], (len(nodes), 3))) for k, comp in enumerate((s.ux, s.uy, s.uz)) if comp is not None]
            continue
        faces = _ids(s.faces)
        if s.kind == "fixed":
            nodes = mesh.face_nodes(faces)
            for d in np.eye(3):
                rows_by_node.append((nodes, np.broadcast_to(d, (len(nodes), 3))))
        elif s.kind == "displacement":
            nodes = mesh.face_nodes(faces)
            for k, comp in enumerate((s.ux, s.uy, s.uz)):
                if comp is not None:
                    rows_by_node.append((nodes, np.broadcast_to(np.eye(3)[k], (len(nodes), 3))))
        else:
            nodes, normals = _node_normals(mesh, faces)
            rows_by_node.append((nodes, normals))
    parts = []
    for k, cluster in enumerate(_clusters(mesh, study)):
        G = np.zeros((6, 6))
        for nodes, dirs in rows_by_node:
            keep = np.isin(nodes, cluster)
            if not keep.any():
                continue
            x = mesh.nodes[nodes[keep]] - center
            d = np.asarray(dirs)[keep]
            R = np.hstack([d, np.cross(x, d) / size])
            G += R.T @ R
        lam, vec = np.linalg.eigh(G)
        top = max(float(lam.max()), 0.0)
        free = vec[:, lam <= RIGID_BODY_TOLERANCE * top] if top > 0 else np.eye(6)
        motions = _describe_motions(free, center, size)
        parts.append({"part": k + 1, "n_nodes": int(len(cluster)), "free": motions})
    free_all = [m["text"] for p in parts for m in p["free"]]
    text = "fully supported" if not free_all else "not supported against: " + "; ".join(
        (f"part {p['part']}: " if len(parts) > 1 else "") + ", ".join(m["text"] for m in p["free"]) for p in parts if p["free"])
    return {"checked": True, "parts": parts, "supported": not free_all, "text": text}


def _describe_motions(free: np.ndarray, center: np.ndarray, size: float) -> list[dict[str, Any]]:
    """Name the free motions: canonical ones first, then any remaining screw axes."""
    if free.shape[1] == 0:
        return []
    P = free @ free.T
    out = []
    taken = []
    for k in range(6):
        e = np.eye(6)[k]
        if np.linalg.norm(P @ e) > 1.0 - 1e-6:
            out.append({"text": _MOTIONS[k], "vector": e.tolist()})
            taken.append(e)
    rest = free
    if taken:
        T = np.array(taken).T
        rest = free - T @ (T.T @ free)
        u, s, _ = np.linalg.svd(rest, full_matrices=False)
        rest = u[:, s > 1e-6]
    for j in range(rest.shape[1]):
        v = rest[:, j]
        t, w = v[:3], v[3:] / size
        if np.linalg.norm(w) * size < 1e-6:
            d = t / np.linalg.norm(t)
            out.append({"text": f"translation along {format_vector(d, 'dimensionless')}", "vector": v.tolist()})
        else:
            axis = w / np.linalg.norm(w)
            point = center + np.cross(w, t) / (w @ w)
            out.append({"text": f"rotation about axis {format_vector(axis, 'dimensionless')} through "
                                f"{format_vector(point, 'length')}", "vector": v.tolist()})
    return out


def setup_summary(mesh: Mesh, study: StudySpec) -> dict[str, Any]:
    """The setup as numbers and text: areas of supported and loaded faces, load resultants, free motions; ``events`` are the
    start velocities (V), rigid walls (W) and general contact (G) of a dynamic event.

    Needs a resolved study (``resolve_study``). All numbers are SI; each item's ``text`` is the readable form
    that ``render_setup`` writes in its legend.
    """
    if not is_resolved(study):
        raise InputError("the study still has face or body selectors that are not ids", code="unresolved_study",
                         hint="resolve the study first (fea.core.study.resolve_study)")
    from fea.studies.describe import item_text

    have = set(int(f) for f in np.unique(mesh.tri_face))
    area, normal_int = face_integrals(mesh)
    volumes = _body_volumes(mesh)
    pairs = np.unique(np.column_stack([mesh.tri_face, mesh.tet_body[mesh.tri_tet]]), axis=0)
    body_of_face: dict[int, set[int]] = {}
    for f, b in pairs:
        body_of_face.setdefault(int(f), set()).add(int(b))
    all_bodies = sorted(volumes)
    lo, hi = mesh.bbox()
    size = float(np.linalg.norm(hi - lo)) or 1.0
    center = 0.5 * (lo + hi)
    warnings: list[str] = []

    def faces_of(sel, where: str) -> list[int]:
        f = _ids(sel)
        missing = [x for x in f if x not in have]
        if missing:
            raise InputError(f"{where} names face(s) {missing} that the mesh does not have", code="unknown_face",
                             hint=f"face ids in this mesh: {sorted(have)[:50]}")
        return f

    def area_of(faces: list[int]) -> float:
        return float(sum(area[f] for f in faces))

    # materials and mass
    body_mat: dict[int, Any] = {}
    for m in study.materials:
        for b in _bodies_of(m.bodies, all_bodies):
            try:
                body_mat[b] = get_material(m.material)
            except InputError as exc:
                warnings.append(f"material of body {b}: {exc.message}")
    bodies = []
    for b in all_bodies:
        mat = body_mat.get(b)
        mass = mat.density * volumes[b] if mat is not None else None
        bodies.append({"id": b, "volume": volumes[b], "material": mat.name if mat else None,
                       "density": mat.density if mat else None, "mass": mass,
                       "text": f"body {b}: {mat.name if mat else 'no material'}, volume {format_quantity(volumes[b], 'volume')}"
                               + (f", mass {format_quantity(mass, 'mass')}" if mass is not None else "")})
    missing_mat = [b["id"] for b in bodies if b["material"] is None]
    if missing_mat:
        warnings.append(f"no material assigned to body {', '.join(map(str, missing_mat))}")
    total_mass = None if missing_mat else float(sum(b["mass"] for b in bodies))

    supports = []
    used_by: dict[int, list[str]] = {}
    for k, s in enumerate(study.supports, 1):
        tag = f"S{k}"
        if s.kind == "edge_displacement":
            supports.append({"tag": tag, "kind": s.kind, "nodes": [int(n) for n in _edge_nodes(mesh, s)], "text": item_text(s)})
            continue
        faces = faces_of(s.faces, tag)
        a = area_of(faces)
        if s.kind == "fixed":
            cons, desc = ["ux", "uy", "uz"], "Fixed support (all displacements zero)"
        elif s.kind == "displacement":
            vals = {"ux": s.ux, "uy": s.uy, "uz": s.uz}
            cons = [c for c, v in vals.items() if v is not None]
            desc = "Prescribed displacement " + ", ".join(
                f"{c} = {format_quantity(v, 'length')}" if v is not None else f"{c} free" for c, v in vals.items())
            if not cons:
                warnings.append(f"{tag} prescribes no displacement component")
        else:
            cons, desc = ["normal"], "Frictionless support (normal displacement zero)"
        for f in faces:
            used_by.setdefault(f, []).append(tag)
        item = {"tag": tag, "kind": s.kind, "faces": faces, "area": a, "constrains": cons,
                "text": f"{desc}; {_faces_text(faces)}, area {format_quantity(a, 'area')}"}
        if s.kind == "displacement":
            item["values"] = {c: v for c, v in (("ux", s.ux), ("uy", s.uy), ("uz", s.uz))}
        supports.append(item)
    for f, tags in sorted(used_by.items()):
        if len(tags) > 1:
            warnings.append(f"face {f} carries more than one support: {', '.join(tags)}")
    supported_faces = set(used_by)

    loads = []
    applied = np.zeros(3)
    applied_known = True
    for k, ld in enumerate(study.loads, 1):
        tag = f"L{k}"
        if ld.kind == "force":
            faces = faces_of(ld.faces, tag)
            a = area_of(faces)
            F = np.asarray(ld.vector, dtype=np.float64)
            traction = F / a if a > 0 else F * np.nan
            resultant = traction * a  # the uniform traction integrated over the faces
            item = {"tag": tag, "kind": "force", "faces": faces, "area": a, "vector": F.tolist(),
                    "magnitude": float(np.linalg.norm(F)), "traction": traction.tolist(), "resultant": resultant.tolist(),
                    "text": f"Force {format_vector(F, 'force')}, |F| {format_quantity(np.linalg.norm(F), 'force')}; "
                            f"{_faces_text(faces)}, area {format_quantity(a, 'area')}, traction "
                            f"{format_quantity(np.linalg.norm(F) / a if a > 0 else float('nan'), 'pressure')}"}
            applied += resultant
        elif ld.kind == "pressure":
            faces = faces_of(ld.faces, tag)
            a = area_of(faces)
            nA = np.sum([normal_int[f] for f in faces], axis=0)
            resultant = -ld.magnitude * nA
            item = {"tag": tag, "kind": "pressure", "faces": faces, "area": a, "magnitude": ld.magnitude,
                    "resultant": resultant.tolist(),
                    "text": f"Pressure {format_quantity(ld.magnitude, 'pressure')} "
                            f"({'pushes into' if ld.magnitude >= 0 else 'pulls out of'} the body); {_faces_text(faces)}, "
                            f"area {format_quantity(a, 'area')}, resultant {format_vector(resultant, 'force')}"}
            applied += resultant
        elif ld.kind == "gravity":
            g = np.asarray(ld.acceleration, dtype=np.float64)
            resultant = (total_mass * g) if total_mass is not None else None
            item = {"tag": tag, "kind": "gravity", "acceleration": g.tolist(), "mass": total_mass,
                    "resultant": resultant.tolist() if resultant is not None else None,
                    "text": f"Gravity {format_vector(g, 'acceleration')}"
                            + (f", weight {format_vector(resultant, 'force')} (mass {format_quantity(total_mass, 'mass')})"
                               if resultant is not None else ", weight unknown (a body has no material)")}
            if resultant is None:
                applied_known = False
            else:
                applied += resultant
        elif ld.kind == "moment":
            faces = faces_of(ld.faces, tag)
            item = {"tag": tag, "kind": "moment", "faces": faces, "area": area_of(faces), "vector": [float(c) for c in ld.vector],
                    "magnitude": float(np.linalg.norm(ld.vector)), "text": item_text(ld)}
        elif ld.kind != "temperature_change":  # a temperature field
            item = {"tag": tag, "kind": ld.kind, "bodies": _bodies_of(ld.bodies, all_bodies), "text": item_text(ld)}
        else:
            bl = _bodies_of(ld.bodies, all_bodies)
            item = {"tag": tag, "kind": "temperature_change", "bodies": bl, "delta": ld.delta,
                    "text": f"Temperature change {'+' if ld.delta > 0 else ''}{format_quantity(ld.delta, 'temperature_delta')} "
                            f"from the stress-free {format_quantity(study.reference_temperature, 'temperature')}; "
                            f"bod{'y' if len(bl) == 1 else 'ies'} {', '.join(map(str, bl))}"}
        if "faces" in item:
            on_support = sorted(set(item["faces"]) & supported_faces)
            if on_support:
                warnings.append(f"{tag} acts on supported {_faces_text(on_support)}; what reaches a fixed face goes straight into the support")
        if item.get("magnitude", 1.0) == 0.0:
            warnings.append(f"{tag} has zero magnitude")
        loads.append(item)

    thermal = []
    heat_in = 0.0
    for k, t in enumerate(study.thermal, 1):
        tag = f"T{k}"
        if t.kind == "internal_heat":
            bl = _bodies_of(t.bodies, all_bodies)
            item = {"tag": tag, "kind": t.kind, "bodies": bl, "power": t.power,
                    "text": f"Internal heat {format_quantity(t.power, 'power')}; bod{'y' if len(bl) == 1 else 'ies'} "
                            f"{', '.join(map(str, bl))}"}
            heat_in += t.power
        else:
            faces = faces_of(t.faces, tag)
            a = area_of(faces)
            where = f"{_faces_text(faces)}, area {format_quantity(a, 'area')}"
            item = {"tag": tag, "kind": t.kind, "faces": faces, "area": a}
            if t.kind == "fixed_temperature":
                item.update(temperature=t.temperature, text=f"Fixed temperature {format_quantity(t.temperature, 'temperature')}; {where}")
            elif t.kind == "heat_flow":
                item.update(power=t.power, text=f"Heat flow {format_quantity(t.power, 'power')} into the body; {where}")
                heat_in += t.power
            elif t.kind == "heat_flux":
                item.update(flux=t.flux, power=t.flux * a,
                            text=f"Heat flux {format_quantity(t.flux, 'heat_flux')} ({format_quantity(t.flux * a, 'power')} in); {where}")
                heat_in += t.flux * a
            elif t.kind == "convection":
                item.update(coefficient=t.coefficient, ambient_temperature=t.ambient_temperature, hA=t.coefficient * a,
                            text=f"Convection h {format_quantity(t.coefficient, 'film_coefficient')}, ambient "
                                 f"{format_quantity(t.ambient_temperature, 'temperature')}; {where}")
            else:
                view = "" if t.view_factor == 1.0 else f", view factor {t.view_factor:g}"
                item.update(emissivity=t.emissivity, view_factor=t.view_factor, ambient_temperature=t.ambient_temperature,
                            text=f"Radiation, emissivity {t.emissivity:.2f}{view}, ambient "
                                 f"{format_quantity(t.ambient_temperature, 'temperature')}; {where}")
        thermal.append(item)

    contacts = []
    for k, c in enumerate(study.contacts, 1):
        tag = f"C{k}"
        fa, fb = faces_of(c.faces_a, tag), faces_of(c.faces_b, tag)
        aa, ab = area_of(fa), area_of(fb)
        fr = f", friction {c.friction:.2f}" if c.kind == "frictional" else ""
        both = sorted(set(fa) & set(fb))
        shared = sorted(set().union(*(body_of_face[f] for f in fa)) & set().union(*(body_of_face[f] for f in fb)))
        if both:
            warnings.append(f"{tag} names {_faces_text(both)} on both sides")
        elif shared:
            warnings.append(f"{tag} pairs faces of the same body ({', '.join(map(str, shared))}); contact normally joins two bodies")
        contacts.append({"tag": tag, "kind": c.kind, "faces_a": fa, "faces_b": fb, "area_a": aa, "area_b": ab,
                         "friction": c.friction,
                         "text": f"Contact, {c.kind}{fr}: {_faces_text(fa)} ({format_quantity(aa, 'area')}) with "
                                 f"{_faces_text(fb)} ({format_quantity(ab, 'area')})"})

    events = [{"tag": f"V{k}", "kind": "initial_velocity", "velocity": [float(c) for c in v.velocity], "text": item_text(v)}
              for k, v in enumerate(study.initial_velocity, 1)]
    events += [{"tag": f"W{k}", "kind": "rigid_wall", "point": [float(c) for c in w.point], "normal": [float(c) for c in w.normal], "text": item_text(w)}
               for k, w in enumerate(study.rigid_walls, 1)]
    if study.general_contact is not None:
        events.append({"tag": "G1", "kind": "general_contact", "friction": study.general_contact.friction,
                       "bodies": _bodies_of(study.general_contact.bodies, all_bodies), "text": item_text(study.general_contact)})

    if study.type in STRUCTURAL_TYPES:
        rigid = _rigid_body(mesh, study, center, size)
        if study.contacts and any(c.kind != "bonded" for c in study.contacts):
            rigid["note"] = "contact pairs are counted as joining their parts; sliding contact may leave more motion free"
    else:
        rigid = {"checked": False, "text": "not a structural study"}
    if study.type in THERMAL_TYPES and not any(t["kind"] in ("fixed_temperature", "convection", "radiation") for t in thermal):
        warnings.append("no fixed temperature, convection or radiation: the temperature level is not determined")

    totals = {"applied_force": applied.tolist() if applied_known else None,
              "applied_force_partial": applied.tolist(),
              "heat_input": heat_in,
              "text": (f"Net applied force {format_vector(applied, 'force')}" if applied_known
                       else f"Net applied force without gravity {format_vector(applied, 'force')}")}
    lines = [f"{x['tag']} {x['text']}" for x in [*supports, *loads, *thermal, *contacts, *events]]
    lines += [totals["text"], f"Supports: {rigid['text']}", *[b["text"] for b in bodies]]
    lines += [f"Warning: {w}" for w in warnings]
    return {
        "study": {"name": study.name, "type": study.type.value},
        "model": {"bbox_min": lo.tolist(), "bbox_max": hi.tolist(), "size": (hi - lo).tolist(), "n_nodes": mesh.n_nodes,
                  "n_tets": mesh.n_tets, "n_dof": mesh.n_dof, "bodies": bodies, "mass": total_mass,
                  "face_area": {str(f): area[f] for f in sorted(area)}},
        "supports": supports, "loads": loads, "thermal": thermal, "contacts": contacts, "events": events,
        "totals": totals, "rigid_body": rigid, "warnings": warnings, "lines": lines,
    }


# ================================================================================ symbols
def _sample_points(mesh: Mesh, faces: list[int], n: int, min_gap: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Up to ``n`` points about ``min_gap`` or more apart in the interior of the faces, with the outward normals there.

    Starts from farthest-point sampling of the triangle centres, then moves each point to the area centroid of
    the triangles nearest to it (Lloyd), which pulls the points off the rim: an arrow on a corner would seem to
    load the neighbouring faces too. Every point returned is a triangle centre, so it lies on the faces.
    """
    tri = mesh.face_tris(faces)
    a, normals = mesh.tri_areas_normals(tri)
    c = mesh.nodes[mesh.tris[tri, :3]].mean(axis=1)
    centroid = (a[:, None] * c).sum(axis=0) / max(a.sum(), 1e-300)
    chosen = [int(np.argmin(np.linalg.norm(c - centroid, axis=1)))]
    d = np.linalg.norm(c - c[chosen[0]], axis=1)
    while len(chosen) < min(n, len(c)):
        k = int(np.argmax(d))
        if d[k] <= min_gap:
            break
        chosen.append(k)
        d = np.minimum(d, np.linalg.norm(c - c[k], axis=1))
    for _ in range(ARROW_SPREAD_STEPS if len(chosen) > 1 else 0):
        owner = np.argmin(np.stack([np.linalg.norm(c - c[k], axis=1) for k in chosen]), axis=0)
        moved = []
        for j in range(len(chosen)):
            mine = np.flatnonzero(owner == j)
            mean = (a[mine, None] * c[mine]).sum(axis=0) / max(a[mine].sum(), 1e-300)
            moved.append(int(mine[np.argmin(np.linalg.norm(c[mine] - mean, axis=1))]))
        if moved == chosen:
            break
        chosen = moved
    return c[chosen], normals[chosen]


def _arrow_profile(short: bool) -> tuple[np.ndarray, np.ndarray, int]:
    """Unit arrow along +x: (axial position, radius) of its rings from tail to tip, and the points per ring."""
    tip_length, tip_radius, shaft_radius = (0.34, 0.13, 0.045) if short else (0.24, 0.075, 0.025)
    neck = 1.0 - tip_length
    return np.array([0.0, 0.0, neck, neck, 1.0]), np.array([0.0, shaft_radius, shaft_radius, tip_radius, 0.0]), 20


def _arrows(tails: np.ndarray, dirs: np.ndarray, length: float, *, short: bool = False) -> TriShape:
    """Solid arrows of one ``length`` from ``tails`` along the unit vectors ``dirs``, as one shape."""
    axial, radius, sides = _arrow_profile(short)
    ang = 2.0 * np.pi * np.arange(sides) / sides
    rings = len(axial)
    k = np.arange(sides)
    k1 = (k + 1) % sides
    quads = [np.concatenate([np.column_stack([r * sides + k, r * sides + k1, (r + 1) * sides + k1]),
                             np.column_stack([r * sides + k, (r + 1) * sides + k1, (r + 1) * sides + k])]) for r in range(rings - 1)]
    template = np.concatenate(quads)
    points, tris = [], []
    for j, (tail, d) in enumerate(zip(np.atleast_2d(tails), np.atleast_2d(dirs), strict=True)):
        e1 = np.cross(d, np.eye(3)[int(np.argmin(np.abs(d)))])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(d, e1)
        ring = np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2  # (sides, 3)
        p = tail + length * (axial[:, None, None] * d + radius[:, None, None] * ring[None])
        points.append(p.reshape(-1, 3))
        tris.append(template + j * rings * sides)
    return TriShape(np.concatenate(points), np.concatenate(tris))


def _curved_arrow(axis: np.ndarray, front: np.ndarray, size: float) -> TriShape:
    """An arrow bent around ``axis`` through the origin, turning by the right-hand rule. ``front`` is a unit vector across
    the axis: the head lies there, so it is in sight from that side."""
    start, neck, tip = np.radians(MOMENT_TURN_DEG)
    head = np.linspace(neck, tip, 7)
    angle = np.concatenate([[start], np.linspace(start, neck, 32), head])
    radius = size * np.concatenate([[0.0], np.full(32, MOMENT_TUBE), MOMENT_HEAD * (tip - head) / (tip - neck)])
    across = np.cross(axis, front)
    out = np.cos(angle)[:, None] * front + np.sin(angle)[:, None] * across  # (rings, 3): from the axis to the middle of the tube
    sides = 16
    around = 2.0 * np.pi * np.arange(sides) / sides
    points = (MOMENT_RADIUS * size * out[:, None] + radius[:, None, None] * (np.cos(around)[None, :, None] * out[:, None] - np.sin(around)[None, :, None] * axis))
    k = np.arange(sides)
    k1 = (k + 1) % sides
    tris = [np.concatenate([np.column_stack([r * sides + k, r * sides + k1, (r + 1) * sides + k1]),
                            np.column_stack([r * sides + k, (r + 1) * sides + k1, (r + 1) * sides + k])]) for r in range(len(angle) - 1)]
    return TriShape(points.reshape(-1, 3), np.concatenate(tris))


def _moment_symbol(point: np.ndarray, normal: np.ndarray, vector: np.ndarray, size: float, view_dir: np.ndarray) -> tuple[TriShape, np.ndarray]:
    """The symbol of a moment, standing on the face at ``point``, and places on it where its tag may start.

    It is moved out along the normal until all of it is clear of the face, whichever way the axis points.
    """
    axis = vector / np.linalg.norm(vector)
    front = view_dir - (view_dir @ axis) * axis
    if np.linalg.norm(front) < 1e-6:  # looking along the axis: every side is in sight
        front = np.cross(axis, np.eye(3)[int(np.argmin(np.abs(axis)))])
    front = front / np.linalg.norm(front)
    L = MOMENT_AXIS_LENGTH * size
    tail = -0.5 * L * axis
    # two heads, as a moment vector is drawn, tell it from a force
    parts = [_arrows(tail[None], axis[None], L), _arrows(tail[None], axis[None], 0.8 * L), _curved_arrow(axis, front, size)]
    starts = np.cumsum([0] + [len(p.points) for p in parts[:-1]])
    points = np.concatenate([p.points for p in parts])
    middle = point + normal * (0.01 * size - float((points @ normal).min()))
    shape = TriShape(middle + points, np.concatenate([p.tris + s for p, s in zip(parts, starts, strict=True)]))
    return shape, middle + np.array([tail, -tail, MOMENT_RADIUS * size * front])


def _vector_tails(points: np.ndarray, normals: np.ndarray, d: np.ndarray, length: float, size: float) -> np.ndarray:
    """Arrow tails for one direction on a face: tips touch the face where the arrow pushes into it, tails elsewhere.

    An arrow that starts on the face and points into the body would be hidden inside the part.
    """
    into = normals @ d < INTO_FACE_COSINE
    return np.where(into[:, None], points - d * length, points + normals * 0.01 * size)


def _beside(view_dir: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Unit vector across the view and across ``d``, for an arrow that stands beside the part; also when looking along ``d``."""
    side = np.cross(view_dir, d)
    if np.linalg.norm(side) < 1e-6:
        side = np.cross(view_dir, np.eye(3)[int(np.argmin(np.abs(view_dir)))])
    return side / np.linalg.norm(side)


def _wall_lines(mesh: Mesh, wall: dict, size: float, center: np.ndarray) -> list[np.ndarray]:
    """A hatched rectangle in the plane of a rigid wall, behind the part; empty when the wall is far from it."""
    n = np.asarray(wall["normal"]) / np.linalg.norm(wall["normal"])
    gap = float((center - np.asarray(wall["point"])) @ n)
    if abs(gap) > WALL_NEAR * size:
        return []
    e1 = np.cross(n, np.eye(3)[int(np.argmin(np.abs(n)))])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    lo, hi = mesh.bbox()
    a, b = (0.5 * float((hi - lo) @ np.abs(e)) + WALL_MARGIN * size for e in (e1, e2))
    mid = center - gap * n

    def at(u: float, v: float) -> np.ndarray:
        return mid + u * a * e1 + v * b * e2

    lines = [np.array([at(-1, -1), at(1, -1), at(1, 1), at(-1, 1), at(-1, -1)])]
    for o in np.linspace(-2.0, 2.0, WALL_HATCHES + 2)[1:-1]:  # v = u + o, cut to the rectangle
        u0, u1 = max(-1.0, -1.0 - o), min(1.0, 1.0 - o)
        lines.append(np.array([at(u0, u0 + o), at(u1, u1 + o)]))
    return lines


def _symbols(mesh: Mesh, summary: dict, size: float, center: np.ndarray, view_dir: np.ndarray):
    """3D arrows for loads, start velocities and prescribed displacements: list of (tag, kind, shape, places (n, 3) where the
    tag may start: the arrow tails)."""
    out = []
    for ld in summary["loads"]:
        if ld["kind"] == "force" and ld["magnitude"] > 0:
            L = FORCE_ARROW_LENGTH * size
            pts, nrm = _sample_points(mesh, ld["faces"], FORCE_ARROWS_MAX, ARROW_MIN_GAP * size)
            d = np.asarray(ld["vector"]) / ld["magnitude"]
            tails = _vector_tails(pts, nrm, d, L, size)
            out.append((ld["tag"], "force", _arrows(tails, np.repeat(d[None], len(pts), 0), L), tails))
        elif ld["kind"] == "pressure" and ld["magnitude"] != 0:
            L = PRESSURE_ARROW_LENGTH * size
            pts, nrm = _sample_points(mesh, ld["faces"], PRESSURE_ARROWS_MAX, ARROW_MIN_GAP * size)
            if ld["magnitude"] > 0:  # into the body: tips on the face
                tails, dirs = pts + nrm * L, -nrm
            else:
                tails, dirs = pts, nrm
            out.append((ld["tag"], "pressure", _arrows(tails, dirs, L, short=True), tails))
        elif ld["kind"] == "moment" and ld["magnitude"] > 0:  # one symbol: a couple belongs to its faces together
            pts, nrm = _sample_points(mesh, ld["faces"], 1)
            shape, starts = _moment_symbol(pts[0], nrm[0], np.asarray(ld["vector"]), size, view_dir)
            out.append((ld["tag"], "moment", shape, starts))
        elif ld["kind"] == "gravity":
            g = np.asarray(ld["acceleration"])
            if np.linalg.norm(g) == 0:
                continue
            d = g / np.linalg.norm(g)
            L = GRAVITY_ARROW_LENGTH * size
            side = _beside(view_dir, d)
            lo, hi = mesh.bbox()
            half = 0.5 * float(np.abs((hi - lo) @ np.abs(side)))
            mid = center + side * (half + 0.12 * size)
            tail = mid - d * L / 2
            out.append((ld["tag"], "gravity", _arrows(tail[None], d[None], L), tail[None]))
    moving = [e for e in summary["events"] if e["kind"] == "initial_velocity" and any(e["velocity"])]
    for k, e in enumerate(moving[:VELOCITY_ARROWS_MAX]):  # on the side of the part where gravity is not
        d = np.asarray(e["velocity"]) / np.linalg.norm(e["velocity"])
        side = _beside(view_dir, d)
        lo, hi = mesh.bbox()
        L = VELOCITY_ARROW_LENGTH * size
        tail = center - side * (0.5 * float((hi - lo) @ np.abs(side)) + (0.12 + 0.07 * k) * size) - d * L / 2
        out.append((e["tag"], "initial_velocity", _arrows(tail[None], d[None], L), tail[None]))
    for s in summary["supports"]:
        if s["kind"] == "displacement":
            u = np.array([v or 0.0 for v in s["values"].values()])
            if np.linalg.norm(u) == 0:
                continue
            d = u / np.linalg.norm(u)
            L = DISPLACEMENT_ARROW_LENGTH * size
            pts, nrm = _sample_points(mesh, s["faces"], DISPLACEMENT_ARROWS_MAX, ARROW_MIN_GAP * size)
            tails = _vector_tails(pts, nrm, d, L, size)
            out.append((s["tag"], "displacement", _arrows(tails, np.repeat(d[None], len(pts), 0), L), tails))
    return out


def _pattern(shape: tuple[int, int], kind: str) -> np.ndarray:
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W]
    step = 9 * SUPERSAMPLE
    if kind == "hatch":
        return (xx + yy) % step < SUPERSAMPLE + 1
    if kind == "backhatch":
        return (xx - yy) % step < SUPERSAMPLE + 1
    r = SUPERSAMPLE + 1
    return ((xx % step - step // 2) ** 2 + (yy % step - step // 2) ** 2) <= r * r


def _contact_skin(ids: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The pixels of a line around everything these faces cover, at a small distance; it stops at the arrows in front of it."""
    from scipy.ndimage import distance_transform_edt

    on = np.isin(ids, faces)
    if not on.any():
        return on
    near, far = (SUPERSAMPLE * d for d in CONTACT_SKIN_PX)
    away = distance_transform_edt(~on)
    line = (away > near) & (away <= far)
    symbol = ids == SYMBOL_ID
    return line & (distance_transform_edt(~symbol) > far) if symbol.any() else line


def _outline_paths(mesh: Mesh, faces: list[int]) -> list[np.ndarray]:
    """The border of a face set as chains of points (n, 3) through the mid-nodes, so dashes run on evenly."""
    t = mesh.tris[mesh.face_tris(faces)].astype(np.int64)
    e = np.concatenate([t[:, [a, b, m]] for a, b, m in ((0, 1, 3), (1, 2, 4), (2, 0, 5))])
    _, inv, cnt = np.unique(np.sort(e[:, :2], axis=1), axis=0, return_inverse=True, return_counts=True)
    border = e[cnt[inv.ravel()] == 1].tolist()
    at: dict[int, list[int]] = {}
    for k, (a, b, _) in enumerate(border):
        at.setdefault(a, []).append(k)
        at.setdefault(b, []).append(k)
    left = [True] * len(border)
    paths = []
    for start in range(len(border)):
        if not left[start]:
            continue
        left[start] = False
        a, b, m = border[start]
        chain, end = [a, m, b], b
        while True:
            k = next((k for k in at[end] if left[k]), None)
            if k is None:
                break
            left[k] = False
            a, b, m = border[k]
            end = b if a == end else a
            chain += [m, end]
        paths.append(mesh.nodes[chain])
    return paths


def _draw_outline(canvas: Canvas, frame: Frame, paths: list[np.ndarray], ox: int, oy: int, *, color: str,
                  hidden_color: str, casing: bool = True) -> None:
    """Draw 3D chains: solid where in front, dashed where hidden (z-buffer test)."""
    cam = frame.camera
    H, W = frame.ids.shape
    tol = 2e-3 * float(np.linalg.norm(cam.scale * np.array([cam.width, cam.height]))) + 2 * cam.scale
    for path in paths:
        x, y, toward = cam.project(path)
        s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])  # length along the drawn line
        if s[-1] < 1e-9:
            continue
        at = np.linspace(0.0, s[-1], max(2, int(s[-1] / OUTLINE_STEP_PX) + 1))
        xs, ys, ts = np.interp(at, s, x), np.interp(at, s, y), np.interp(at, s, toward)
        i = np.clip((ys * SUPERSAMPLE).astype(int), 0, H - 1)
        j = np.clip((xs * SUPERSAMPLE).astype(int), 0, W - 1)
        front = ts >= frame.toward[i, j] - tol
        front = front[:-1] & front[1:]
        dash = (0.5 * (at[:-1] + at[1:]) / HIDDEN_DASH_PX).astype(int) % 2 == 0
        state = np.where(front, 2, np.where(dash, 1, 0))  # 2 solid, 1 dash, 0 gap
        cuts = np.flatnonzero(np.diff(state)) + 1
        for a, b in zip(np.concatenate([[0], cuts]), np.concatenate([cuts, [len(state)]]), strict=True):
            pts = list(zip(ox + xs[a: b + 1], oy + ys[a: b + 1], strict=True))
            if state[a] == 2:
                if casing:
                    canvas.line(pts, fill=INK, width=4.6)
                canvas.line(pts, fill=color, width=2.4)
            elif state[a] == 1:
                canvas.line(pts, fill=hidden_color, width=2.0)


# ================================================================================ legend
def _arrow_icon(canvas: Canvas, sb, direction, color: str) -> None:
    """Legend arrow in the direction the arrows have on the picture; seen end-on it is a dot or a cross."""
    cx, cy, r = 0.5 * (sb[0] + sb[2]), 0.5 * (sb[1] + sb[3]), 0.5 * (sb[2] - sb[0])
    if direction is None:  # pressure on faces with no common direction: an arrow onto a surface
        canvas.arrow2d((cx, sb[1]), (cx, sb[3] - 2), fill=color, width=2.2, head=7)
        canvas.line([(sb[0], sb[3]), (sb[2], sb[3])], fill=INK, width=1.6)
        return
    v = np.asarray(direction, dtype=np.float64)
    n = float(np.hypot(v[0], v[1]))
    if n < 0.2:
        canvas.ring(cx, cy, 0.8 * r, color=color, width=1.8)
        if v[2] > 0:
            canvas.dot(cx, cy, 2.2, fill=color, ring=None)
        else:
            q = 0.5 * r
            canvas.line([(cx - q, cy - q), (cx + q, cy + q)], fill=color, width=1.6)
            canvas.line([(cx - q, cy + q), (cx + q, cy - q)], fill=color, width=1.6)
        return
    ux, uy = r * v[0] / n, r * v[1] / n
    canvas.arrow2d((cx - ux, cy - uy), (cx + ux, cy + uy), fill=color, width=2.2, head=7)


def _turn_icon(canvas: Canvas, sb, direction, color: str) -> None:
    """Legend symbol of a moment: a curved arrow that turns as on the picture, or the two-headed axis when that lies in it."""
    cx, cy, r = 0.5 * (sb[0] + sb[2]), 0.5 * (sb[1] + sb[3]), 0.5 * (sb[2] - sb[0])
    if direction is None:
        return
    x, y, toward = direction
    if abs(toward) < 0.3:
        n = math.hypot(x, y)
        ux, uy = r * x / n, r * y / n
        canvas.arrow2d((cx - ux, cy - uy), (cx + ux, cy + uy), fill=color, width=2.0, head=6)
        canvas.arrow2d((cx - ux, cy - uy), (cx + 0.4 * ux, cy + 0.4 * uy), fill=color, width=2.0, head=6)
        return
    sense = 1.0 if toward > 0 else -1.0  # an axis towards the viewer turns counter-clockwise

    def at(degrees: float) -> tuple[float, float]:
        t = math.radians(90.0 + sense * degrees)
        return cx + 0.85 * r * math.cos(t), cy - 0.85 * r * math.sin(t)

    canvas.line([at(a) for a in range(-250, -29, 20)], fill=color, width=2.0)
    canvas.arrow2d(at(-40.0), at(15.0), fill=color, width=2.0, head=7)


def _legend(canvas: Canvas, box, entries: list[tuple], footer: list[str], px: int) -> list[str]:
    """Right-hand legend: (tag, text, colour, pattern-or-symbol, arrow direction) entries, then footer lines."""
    x0, y0, x1, y1 = box
    canvas.line([(x0 + 0.5, y0), (x0 + 0.5, y1)], fill=PANEL_RULE, width=1.0)
    pad = 0.6 * px
    for lpx in range(max(FONT_MIN_PX - 1, px - 3), FONT_MIN_PX - 2, -1):  # shrink the text until every line fits
        lh = 1.32 * lpx
        sw = 1.3 * lpx
        tx = x0 + pad + sw + 0.5 * lpx
        # the tag is drawn bold, which is wider than the wrapping below takes it to be
        width = x1 - tx - pad - max((canvas.text_size(e[0], lpx, True)[0] - canvas.text_size(e[0], lpx)[0] for e in entries), default=0.0)
        footer_lines = sum(len(canvas.wrap(line, lpx, x1 - x0 - 2 * pad)) for line in footer)
        need = 1.7 * lpx + sum(lh * len(canvas.wrap(f"{e[0]}  {e[1]}", lpx, width)) + 0.35 * lpx for e in entries)
        end = y1 - lh * (footer_lines + 1)
        if y0 + pad + need <= end:
            break
    else:  # not even with the smallest text: keep room for the line that says so
        end -= lh * len(canvas.wrap(f"... {len(entries)} more in the returned data", lpx, x1 - x0 - 2 * pad))
    y = y0 + pad
    drawn: list[str] = []
    canvas.text(x0 + pad, y, "Legend", lpx + 1, bold=True)
    y += 1.7 * lpx
    for n_done, (tag, text, color, mark, direction) in enumerate(entries):
        lines = canvas.wrap(f"{tag}  {text}", lpx, width)
        if y + lh * len(lines) > end:
            more = f"... {len(entries) - n_done} more in the returned data"
            for part in canvas.wrap(more, lpx, x1 - x0 - 2 * pad):
                canvas.text(x0 + pad, y, part, lpx, fill=INK_SECONDARY)
                y += lh
            drawn.append(more)
            break
        if color is not None:
            sb = (x0 + pad, y + 0.1 * lpx, x0 + pad + sw, y + 0.1 * lpx + sw)
            if mark == "arrow":
                _arrow_icon(canvas, sb, direction, color)
            elif mark == "turn":
                _turn_icon(canvas, sb, direction, color)
            elif mark == "skin":  # the part with the line around it
                canvas.rect((sb[0] + 4, sb[1] + 4, sb[2] - 4, sb[3] - 4), fill=PART_GREY)
                canvas.rect(sb, outline=color, width=1.6, radius=3.0)
            elif mark == "outline":  # a white line with a dark casing, as on the picture
                canvas.rect(sb, outline=INK, width=4.0)
                canvas.rect((sb[0] + 1.1, sb[1] + 1.1, sb[2] - 1.1, sb[3] - 1.1), outline=SURFACE, width=1.8)
            else:
                canvas.rect(sb, fill=color, outline=INK, width=0.8)
                if mark in ("hatch", "backhatch"):
                    for k in range(-3, 4):
                        o = k / 4  # offset as a fraction of the side; the line clipped to the square
                        ta, tb = max(0.0, -o), min(1.0, 1.0 - o)
                        if tb <= ta:
                            continue
                        if mark == "hatch":
                            a, b = (sb[0] + (o + ta) * sw, sb[3] - ta * sw), (sb[0] + (o + tb) * sw, sb[3] - tb * sw)
                        else:
                            a, b = (sb[0] + (o + ta) * sw, sb[1] + ta * sw), (sb[0] + (o + tb) * sw, sb[1] + tb * sw)
                        canvas.line([a, b], fill=INK, width=1.0)
                elif mark == "dots":
                    for a in (0.3, 0.7):
                        for b in (0.3, 0.7):
                            canvas.dot(sb[0] + a * sw, sb[1] + b * sw, 1.6, fill=INK, ring=None)
        for k, line in enumerate(lines):
            if k == 0:
                canvas.text(tx, y, tag, lpx, bold=True)
                canvas.text(tx + canvas.text_size(tag + "  ", lpx, True)[0], y, line[len(tag) + 2:], lpx)
            else:
                canvas.text(tx, y, line, lpx)
            y += lh
        drawn.append(f"{tag} {text}")
        y += 0.35 * lpx
    wrapped = [canvas.wrap(line, lpx, x1 - x0 - 2 * pad) for line in footer]
    n_lines = sum(len(w) for w in wrapped)
    y = max(y + 0.3 * lpx, y1 - lh * (n_lines + 0.5))
    for line, parts in zip(footer, wrapped, strict=True):
        for part in parts:
            if y > y1 - lh:
                break
            canvas.text(x0 + pad, y, part, lpx, fill=INK)
            y += lh
        drawn.append(line)
    return drawn


# =========================================================================== render_setup
def _mix(color: str, alpha: float) -> tuple[int, int, int]:
    c, g = np.array(_rgb(color), float), np.array(_rgb(PART_GREY), float)
    return tuple(int(round(v)) for v in alpha * c + (1 - alpha) * g)


def _face_colours(summary: dict) -> tuple[dict[int, tuple[int, int, int]], dict[int, str]]:
    """Face -> tint (RGB) by priority (supports, face loads, thermal); face -> support pattern."""
    tint: dict[int, tuple[int, int, int]] = {}
    pattern: dict[int, str] = {}
    for s in summary["supports"]:
        for f in s.get("faces", []):
            tint.setdefault(f, _mix(COLORS[s["kind"]], TINT_ALPHA[s["kind"]]))
            pattern.setdefault(f, PATTERNS[s["kind"]])
    for ld in summary["loads"]:
        if ld["kind"] in _FACE_LOAD_KINDS:
            for f in ld["faces"]:
                tint.setdefault(f, _mix(COLORS[ld["kind"]], TINT_ALPHA["load"]))
    for kind in _THERMAL_ORDER:
        for t in summary["thermal"]:
            if t["kind"] == kind:
                for f in t["faces"]:
                    tint.setdefault(f, _mix(COLORS[kind], TINT_ALPHA["thermal"]))
    return tint, pattern


def _tag_text(item: dict) -> str:
    k = item["kind"]
    if k == "force":
        return f"{item['tag']} {format_quantity(item['magnitude'], 'force')}"
    if k == "pressure":
        return f"{item['tag']} {format_quantity(item['magnitude'], 'pressure')}"
    if k == "moment":
        return f"{item['tag']} {format_quantity(item['magnitude'], 'moment')}"
    if k == "general_contact":
        return f"{item['tag']} contact" + (f", friction {item['friction']:.3g}" if item["friction"] else "")
    if k == "initial_velocity":
        return f"{item['tag']} {format_quantity(float(np.linalg.norm(item['velocity'])), 'velocity')}"
    if k == "gravity":
        return f"{item['tag']} g {format_quantity(float(np.linalg.norm(item['acceleration'])), 'acceleration')}"
    if k == "fixed_temperature":
        return f"{item['tag']} {format_quantity(item['temperature'], 'temperature')}"
    if k == "heat_flow":
        return f"{item['tag']} {format_quantity(item['power'], 'power')}"
    if k == "heat_flux":
        return f"{item['tag']} {format_quantity(item['flux'], 'heat_flux')}"
    if k == "convection":
        return f"{item['tag']} h {format_quantity(item['coefficient'], 'film_coefficient')}"
    return item["tag"]


def render_setup(mesh: Mesh, study: StudySpec, path: str | Path, *, view: ViewSpec = "iso",
                 size: tuple[int, int] = DEFAULT_SIZE, legend: bool = True) -> RenderInfo:
    """The part in grey with every support, load, thermal condition and contact drawn and listed with its values.

    ``view="auto"`` picks the view that shows the most supported and loaded faces. Conditions on faces the
    view does not show are drawn as dashed outlines and named in ``data["tags_hidden"]``; ``data["tags_drawn"]``
    lists every tag on the picture and ``data["tags_not_drawn"]`` those only in the legend (whole-body
    conditions, a turning motion, a wall far away, or no room). ``data["note_lines"]`` are the last lines
    of ``legend``, which say what this view hides.
    """
    t0 = time.perf_counter()
    W, H = (int(v) for v in size)
    summary = setup_summary(mesh, study)
    surf = mesh_surface(mesh)
    tint, pattern = _face_colours(summary)
    canvas = Canvas(W, H)
    px = font_px(W, H)
    side_w = int(LEGEND_WIDTH_FRACTION * W) if legend else 0
    items = [*summary["supports"], *summary["loads"], *summary["thermal"], *summary["events"]]
    if view == "auto":
        weights: dict[int, float] = {}
        for it in items:
            for f in it.get("faces", []):
                weights[f] = weights.get(f, 0.0) + (AUTO_VIEW_SUPPORT_WEIGHT if it["tag"].startswith("S") else 1.0)
        view = choose_views(mesh, sorted(weights), max_views=1, weights=weights)[0] if weights else "iso"
    _, vdir, _ = view_direction(view)
    title = f"Setup: {study.name} ({study.type.value}), {describe_direction(vdir)}"
    lay, _ = _layout(canvas, px, ["x"], side_w, title)
    vx0, vy0, vx1, vy1 = lay.view
    vw, vh = vx1 - vx0, vy1 - vy0
    syms = _symbols(mesh, summary, surf.size, surf.center, vdir)
    walls = {e["tag"]: _wall_lines(mesh, e, surf.size, surf.center) for e in summary["events"] if e["kind"] == "rigid_wall"}
    extra = [s[2].points for s in syms] + [line for lines in walls.values() for line in lines]
    grey = _rgb(PART_GREY)
    rgb = np.array([tint.get(int(f), grey) for f in surf.face], dtype=np.uint8)
    with Scene(vw, vh, asked=(W, H)) as scene:
        scene.add(surf.shape(), cell_rgb=rgb, ids=surf.face, smooth=surf.curved)
        for _, kind, poly, _ in syms:
            scene.add(poly, color=COLORS[kind], ids=SYMBOL_ID, smooth=True, solid=False)
        cam = fit_camera(np.vstack([surf.points, *extra]), view, vw, vh)
        frame = scene.render(cam)
    img = frame.shaded
    for f, kind in pattern.items():
        m = frame.ids == f
        if m.any():
            blend(img, m & _pattern(m.shape, kind), INK, 0.6)
    blend(img, outline_mask(frame.ids), INK, 0.85)
    skin_at: dict[str, tuple[float, float]] = {}  # general contact -> where its tag starts
    for e in summary["events"]:
        if e["kind"] == "general_contact":
            skin = _contact_skin(frame.ids, np.unique(mesh.tri_face[np.isin(mesh.tet_body[mesh.tri_tet], e["bodies"])]))
            blend(img, skin, COLORS["general_contact"], 1.0)
            yy, xx = np.nonzero(skin)
            if len(xx):
                far = int(np.argmax(np.hypot(xx - xx.mean(), yy - yy.mean())))
                skin_at[e["tag"]] = ((xx[far] + 0.5) / SUPERSAMPLE, (yy[far] + 0.5) / SUPERSAMPLE)
    canvas.paste(img, vx0, vy0)
    pix = frame.face_pixels()
    ids1 = frame.ids_out()
    out_of_view: dict[str, list[int]] = {}  # condition -> its faces that this view does not show
    for item in items:
        dark = [f for f in item.get("faces", []) if f not in pix]
        if dark:
            out_of_view[item["tag"]] = dark
            _draw_outline(canvas, frame, _outline_paths(mesh, dark), vx0, vy0, color=COLORS[item["kind"]],
                          hidden_color=COLORS[item["kind"]], casing=False)
    for c in summary["contacts"]:
        dark = [f for f in c["faces_a"] + c["faces_b"] if f not in pix]
        if dark:
            out_of_view[c["tag"]] = dark
        for faces in (c["faces_a"], c["faces_b"]):
            _draw_outline(canvas, frame, _outline_paths(mesh, faces), vx0, vy0, color=SURFACE, hidden_color=INK)
    for lines in walls.values():
        _draw_outline(canvas, frame, lines, vx0, vy0, color=COLORS["rigid_wall"], hidden_color=COLORS["rigid_wall"], casing=False)
    for item in items:
        if "nodes" in item:  # an edge has no face to colour: a dot on each of its nodes
            for x, y in zip(*cam.project(mesh.nodes[item["nodes"]])[:2], strict=True):
                canvas.dot(vx0 + float(x), vy0 + float(y), 3.0, fill=COLORS[item["kind"]], ring=None)
    draw_triad(canvas, cam, vx0 + TRIAD_INSET, vy0 + vh - 44, px=max(FONT_MIN_PX - 1, px - 4))
    placer = Placer(ids1, reserved=[(2, vh - 86, TRIAD_INSET + 52, vh - 4)])
    tags_drawn: list[str] = []
    crowded: list[str] = []
    regions = _face_regions(ids1, sorted(pix))
    # an arrow tail that is in front carries the tag of its load
    tail_of: dict[str, tuple[float, float]] = {}
    tol = 2e-3 * surf.size + 2.0 * cam.scale
    for tag, _, _, tails in syms:
        x, y, tw = cam.project(tails)
        for k in range(len(tails)):
            i, j = int(y[k] * SUPERSAMPLE), int(x[k] * SUPERSAMPLE)
            if (0 <= i < frame.ids.shape[0] and 0 <= j < frame.ids.shape[1]
                    and (frame.ids[i, j] in (0, SYMBOL_ID) or tw[k] >= frame.toward[i, j] - tol)):
                tail_of[tag] = (float(x[k]), float(y[k]))
                break

    def put(item: dict, text: str, anchor: tuple[float, float], hollow: bool) -> None:
        bw, bh = label_box_size(canvas, text, px - 2)
        res = placer.near(anchor, bw, bh, own=anchor)
        if res is None:
            crowded.append(item["tag"])
            return
        color = COLORS["contact" if item["tag"].startswith("C") else item["kind"]]
        placer.add(*res)
        draw_label(canvas, res[0], text, px - 2, ox=vx0, oy=vy0, border=color, border_width=2.0, leader=res[1],
                   leader_color=color, hollow=hollow)
        tags_drawn.append(item["tag"])

    def spot(faces: list[int]) -> tuple[float, float]:
        """A visible pixel in the middle of the largest visible face."""
        f = max(faces, key=lambda q: (pix[q], -q))
        sl = regions[f]
        yy, xx = np.nonzero(ids1[sl] == f)
        k = len(yy) // 2
        return sl[1].start + xx[k] + 0.5, sl[0].start + yy[k] + 0.5

    # arrows first, then faces, then contacts; hidden faces get their tag at their projected middle
    for item in sorted(items, key=lambda it: it["tag"] not in tail_of):
        text = _tag_text(item)
        if item["tag"] in tail_of:
            put(item, text, tail_of[item["tag"]], hollow=False)
            continue
        if walls.get(item["tag"]):  # at the corner of the wall that lies clearest of the part
            x, y, _ = cam.project(walls[item["tag"]][0][:4])
            k = int(np.argmax(np.hypot(x - cam.project(surf.center)[0], y - cam.project(surf.center)[1])))
            put(item, text, (float(x[k]), float(y[k])), hollow=False)
            continue
        if item["tag"] in skin_at:
            put(item, text, skin_at[item["tag"]], hollow=False)
            continue
        if "nodes" in item:
            on = mesh.nodes[item["nodes"]]
            x, y, _ = cam.project(on[np.argmin(np.linalg.norm(on - on.mean(axis=0), axis=1))])
            put(item, text, (float(x[0]), float(y[0])), hollow=False)
            continue
        if "faces" not in item:
            continue
        shown = sorted((f for f in item["faces"] if f in regions), key=lambda f: (-pix[f], f))
        if not shown:
            mid = _sample_points(mesh, item["faces"], 1)[0]
            x, y, _ = cam.project(mid)
            put(item, text, (float(x[0]), float(y[0])), hollow=True)
            continue
        bw, bh = label_box_size(canvas, text, px - 2)
        for f in shown:
            sl = regions[f]
            box = placer.inside(ids1[sl] == f, sl[1].start, sl[0].start, bw, bh)
            if box is not None:
                placer.add(box)
                draw_label(canvas, box, text, px - 2, ox=vx0, oy=vy0, border=COLORS[item["kind"]], border_width=2.0)
                tags_drawn.append(item["tag"])
                break
        else:
            put(item, text, spot(shown), hollow=False)
    for c in summary["contacts"]:
        shown = [f for f in c["faces_a"] + c["faces_b"] if f in regions]
        if shown:
            put(c, c["tag"], spot(shown), hollow=False)
        else:
            x, y, _ = cam.project(_sample_points(mesh, c["faces_a"], 1)[0])
            put(c, c["tag"], (float(x[0]), float(y[0])), hollow=True)

    def seen_note(item: dict) -> str:
        dark = out_of_view.get(item["tag"])
        if not dark:
            return ""
        every = len(dark) == len(item.get("faces") or item["faces_a"] + item["faces_b"])
        return "; hidden here, dashed outline" if every else f"; {_faces_text(dark)} hidden here, dashed outline"

    def icon_direction(ld: dict):
        """Screen direction of a load's arrows (x right, y down, z toward the viewer); None if it varies over the faces."""
        if ld["kind"] in ("force", "moment"):
            v = np.asarray(ld["vector"])
        elif ld["kind"] in ("gravity", "initial_velocity"):
            v = np.asarray(ld["acceleration" if ld["kind"] == "gravity" else "velocity"])
        else:
            v = np.asarray(ld["resultant"])
            if np.linalg.norm(v) < ONE_SIDED_FRACTION * abs(ld["magnitude"]) * ld["area"]:
                return None
        n = float(np.linalg.norm(v))
        return None if n == 0 else (*(cam.screen_vector(v) / n), float(v @ cam.direction) / n)

    entries: list[tuple] = []
    for it in summary["supports"]:
        if "nodes" in it:
            entries.append((it["tag"], it["text"], COLORS[it["kind"]], "fill", None))
            continue
        entries.append((it["tag"], it["text"] + seen_note(it), "#{:02x}{:02x}{:02x}".format(*_mix(COLORS[it["kind"]], TINT_ALPHA[it["kind"]])),
                        PATTERNS[it["kind"]], None))
    for ld in summary["loads"]:
        mark = {"force": "arrow", "pressure": "arrow", "gravity": "arrow", "moment": "turn"}.get(ld["kind"], "fill")
        entries.append((ld["tag"], ld["text"] + seen_note(ld), COLORS[ld["kind"]], mark, icon_direction(ld) if mark != "fill" else None))
    for t in summary["thermal"]:
        entries.append((t["tag"], t["text"] + seen_note(t), COLORS[t["kind"]], "fill", None))
    for c in summary["contacts"]:
        entries.append((c["tag"], c["text"] + seen_note(c), COLORS["contact"], "outline", None))
    drawn = {tag for tag, *_ in syms} | {tag for tag, lines in walls.items() if lines} | set(skin_at)
    for e in summary["events"]:
        if e["tag"] not in drawn:
            why = ", too far from the part" if e["kind"] == "rigid_wall" else ""
            entries.append((e["tag"], f"{e['text']}; not drawn{why}", None, None, None))
        elif e["kind"] == "rigid_wall":
            entries.append((e["tag"], e["text"], SURFACE, "hatch", None))
        elif e["kind"] == "general_contact":
            entries.append((e["tag"], e["text"], COLORS[e["kind"]], "skin", None))
        else:
            entries.append((e["tag"], e["text"], COLORS[e["kind"]], "arrow", icon_direction(e)))
    footer = [summary["totals"]["text"], f"Supports: {summary['rigid_body']['text']}",
              *[b["text"] for b in summary["model"]["bodies"]], *[f"Warning: {w}" for w in summary["warnings"]]]
    legend_lines: list[str] = []
    if legend and lay.side is not None:
        legend_lines = _legend(canvas, lay.side, entries, footer, px)
    hidden = list(out_of_view)
    not_drawn = [it["tag"] for it in [*items, *summary["contacts"]] if it["tag"] not in tags_drawn]
    if hidden:
        note = f"On faces this view does not show (outlined with dashes): {', '.join(hidden)}."
    elif any(it.get("faces") for it in items) or summary["contacts"]:
        note = "Every supported and loaded face is visible in this view."
    else:
        note = "No face carries a support or a load."
    if not_drawn:
        note += f" In the legend only: {', '.join(not_drawn)}."
    notes = [note]
    _, note_lines = _layout(canvas, px, notes, side_w)
    _draw_notes(canvas, lay, _cut(note_lines, _note_room(lay, px)), px)
    _draw_title(canvas, lay, title, px)
    canvas.save(path)
    vinfo = ViewInfo(name=cam.name, direction=tuple(float(c) for c in cam.direction), up=tuple(float(c) for c in cam.up),
                     region=lay.view, face_pixels=pix, subpixel=[],
                     hidden=sorted({f for dark in out_of_view.values() for f in dark}), labels=[], unlabelled=[])
    faces_all = [int(f) for f in np.unique(mesh.tri_face)]
    return RenderInfo(path=str(path), kind="setup", width=W, height=H, title=title, views=[vinfo], cameras=[cam.record()],
                      visibility={f: ([cam.name] if f in pix else []) for f in faces_all},
                      not_visible=[f for f in faces_all if f not in pix], legend=[title, *legend_lines, *note_lines],
                      seconds=time.perf_counter() - t0,
                      notes=[*summary["warnings"], *(notes if hidden or not_drawn else [])],
                      data={"summary": summary, "tags_drawn": tags_drawn, "tags_hidden": hidden, "tags_not_drawn": not_drawn, "note_lines": note_lines})


# ============================================================================ render_mesh
def _ramp(values: np.ndarray, lo: float, hi: float, worse_low: bool) -> np.ndarray:
    """Map values to the sequential blue ramp: light = better, dark = worse."""
    t = (values - lo) / (hi - lo) if hi > lo else np.zeros_like(values)
    t = np.clip(t, 0.0, 1.0)
    if worse_low:
        t = 1.0 - t
    stops = np.array([_rgb(c) for c in QUALITY_RAMP], dtype=np.float64)
    pos = t * (len(stops) - 1)
    i = np.minimum(pos.astype(int), len(stops) - 2)
    f = (pos - i)[:, None]
    return np.clip(stops[i] * (1 - f) + stops[i + 1] * f + 0.5, 0, 255).astype(np.uint8)


def _element_sizes(mesh: Mesh) -> np.ndarray:
    x = mesh.nodes[mesh.tets[:, :4]]
    pairs = [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]
    return np.mean([np.linalg.norm(x[:, a] - x[:, b], axis=1) for a, b in pairs], axis=0)


def _element_quality(mesh: Mesh, quality: np.ndarray | str | None) -> tuple[np.ndarray | None, str, str]:
    """The value of each element to colour by (None: plain grey), its name, and whether low or high is worse."""
    if quality is None:
        stored = mesh.meta.get("quality")
        if stored is None:
            return None, "", "low"
        if not isinstance(stored, Mapping):  # one value per element
            return np.asarray(stored, dtype=np.float64).ravel(), "", "low"
        quality = QUALITY_MEASURE  # the mesher's report has no list per element, so the measure is worked out again
    if isinstance(quality, str):
        if quality == "none":
            return None, "", "low"
        if quality not in QUALITY_MEASURES:
            raise InputError(f"unknown quality measure '{quality}'", code="invalid_option", hint=f"one of: {', '.join(QUALITY_MEASURES)}, none")
        from fea.mesh.quality import element_measures

        name, worse = QUALITY_MEASURES[quality]
        return element_measures(mesh)[quality], name, worse
    return np.asarray(quality, dtype=np.float64).ravel(), "", "low"


def render_mesh(mesh: Mesh, path: str | Path, *, quality: np.ndarray | str | None = None, quality_name: str = "quality",
                worse: str | None = None, n_worst: int = WORST_ELEMENTS, view: ViewSpec = "iso",
                size: tuple[int, int] = DEFAULT_SIZE) -> RenderInfo:
    """The surface mesh with its edges, element count and sizes; coloured by the quality of its elements when that is known.

    ``quality`` is one value per tetrahedron, the name of a measure in ``QUALITY_MEASURES`` (worked out here), or
    ``"none"`` for plain grey. Left out, a mesh that carries a quality report (``mesh.meta["quality"]``, which every
    mesher writes) is coloured by ``QUALITY_MEASURE``, the one the report ranks by; any other mesh is grey.
    ``worse`` says whether low or high values are worse (default: as the measure needs, low for values you give). The
    ``n_worst`` worst elements are ringed and numbered: a solid ring when the element shows on the
    surface in this view, a dashed ring at its projected centre when it is inside or hidden.
    """
    t0 = time.perf_counter()
    if worse not in (None, "low", "high"):
        raise InputError("worse must be 'low' or 'high'", code="invalid_option")
    W, H = (int(v) for v in size)
    surf = mesh_surface(mesh)
    sizes = _element_sizes(mesh)
    q, measured, usual = _element_quality(mesh, quality)
    worse = worse or usual
    if measured and quality_name == "quality":
        quality_name = measured
    if q is not None and q.shape != (mesh.n_tets,):
        raise InputError(f"quality needs one value per element ({mesh.n_tets}), got {q.size}", code="invalid_option")
    canvas = Canvas(W, H)
    px = font_px(W, H)
    side_w = int(0.24 * W)
    curved = "curved" if surf.curved else "straight-sided"
    title = f"Mesh: {mesh.n_tets:,} TET10 elements, {mesh.n_nodes:,} nodes, {mesh.n_dof:,} dof ({curved})"
    lay, _ = _layout(canvas, px, ["x", "x"], side_w, title)
    vx0, vy0, vx1, vy1 = lay.view
    vw, vh = vx1 - vx0, vy1 - vy0
    tet_of_tri = mesh.tri_tet[surf.src]
    if q is not None:
        finite = q[np.abs(q) < QUALITY_UNBOUNDED]  # leaves out NaN, and the cap that stands for a flat element's infinity
        lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        rgb = _ramp(np.nan_to_num(q[tet_of_tri], nan=lo if worse == "low" else hi), lo, hi, worse == "low")
    else:
        rgb = np.broadcast_to(np.array(_rgb(PART_GREY), np.uint8), (len(surf.face), 3))
    with Scene(vw, vh, asked=(W, H), smallest=card.SMALLEST_MESH) as scene:
        scene.add(surf.shape(), cell_rgb=rgb, ids=surf.src + 1, smooth=False)
        cam = fit_camera(surf.points, view, vw, vh)
        frame = scene.render(cam)
    img = frame.shaded
    tri_ids = frame.ids
    face_lut = np.concatenate([[0], mesh.tri_face]).astype(np.int64)
    face_img = face_lut[np.where(tri_ids == SYMBOL_ID, 0, tri_ids)]
    blend(img, outline_mask(tri_ids), MESH_EDGE, 0.55)
    blend(img, outline_mask(face_img), INK, 0.9)
    canvas.paste(img, vx0, vy0)
    draw_triad(canvas, cam, vx0 + TRIAD_INSET, vy0 + vh - 44, px=max(FONT_MIN_PX - 1, px - 4))
    placer = Placer(frame.ids_out(), reserved=[(2, vh - 86, TRIAD_INSET + 52, vh - 4)])
    worst_info = []
    if q is not None and n_worst > 0:
        order = np.argsort(q if worse == "low" else -q, kind="stable")
        order = order[np.isfinite(q[order])][:n_worst]
        visible_tris = np.unique(tri_ids[(tri_ids > 0) & (tri_ids != SYMBOL_ID)]) - 1
        vis_tet = {}
        for t in visible_tris:
            vis_tet.setdefault(int(mesh.tri_tet[t]), int(t))
        marks = []
        for rank, e in enumerate(order, 1):
            cent = mesh.nodes[mesh.tets[e, :4]].mean(axis=0)
            if int(e) in vis_tet:
                yy, xx = np.nonzero(tri_ids == vis_tet[int(e)] + 1)
                k = len(yy) // 2
                anchor, on_surface = ((xx[k] + 0.5) / SUPERSAMPLE, (yy[k] + 0.5) / SUPERSAMPLE), True
            else:
                x, y, _ = cam.project(cent[None])
                anchor, on_surface = (float(x[0]), float(y[0])), False
            marks.append((rank, int(e), anchor, on_surface, cent))
        placer.points.extend(m[2] for m in marks)
        for rank, e, anchor, on_surface, cent in marks:
            ax, ay = vx0 + anchor[0], vy0 + anchor[1]
            if on_surface:
                canvas.ring(ax, ay, MARK_RING_PX + 1.2, color=SURFACE, width=5.0)
                canvas.ring(ax, ay, MARK_RING_PX, color=WORST_MARK, width=2.6)
            else:
                canvas.ring(ax, ay, MARK_RING_PX + 1.2, color=SURFACE, width=5.0)
                for k in range(6):
                    arc = [2 * math.pi * (k + 0.6 * j / 4) / 6 for j in range(5)]
                    canvas.line([(ax + MARK_RING_PX * math.cos(t), ay + MARK_RING_PX * math.sin(t)) for t in arc],
                                fill=WORST_MARK, width=2.4)
            text = str(rank)
            bw, bh = label_box_size(canvas, text, px - 4)
            res = placer.near(anchor, bw, bh, own=anchor)
            if res is not None:
                placer.add(*res)
                draw_label(canvas, res[0], text, px - 4, ox=vx0, oy=vy0, border=WORST_MARK, border_width=1.6,
                           leader=res[1], leader_color=WORST_MARK, ring_radius=MARK_RING_PX + 1.0)
            worst_info.append({"rank": rank, "element": e, "quality": float(q[e]), "centroid": cent.tolist(),
                               "on_surface_in_view": on_surface, "labelled": res is not None})
    # side panel: numbers, colour bar, worst list
    sx0, sy0, sx1, sy1 = lay.side
    canvas.line([(sx0 + 0.5, sy0), (sx0 + 0.5, sy1)], fill=PANEL_RULE, width=1.0)
    lpx = max(FONT_MIN_PX - 1, px - 3)
    y = sy0 + 0.6 * px
    side_lines = []
    if q is not None:
        side_width = sx1 - sx0 - 1.2 * px

        def write(top: float, text: str, bold: bool = False, fill: str = INK) -> float:
            """Write ``text`` into the panel, wrapped to its width; the place for the next line."""
            for part in canvas.wrap(text, lpx, side_width, bold):
                canvas.text(sx0 + 0.6 * px, top, part, lpx, bold=bold, fill=fill)
                top += 1.3 * lpx
            return top

        heading = f"{quality_name} ({worse} is worse)"
        side_lines.append(heading)
        y = write(y, heading, bold=True) + 0.4 * lpx
        bar_h = 0.27 * (sy1 - sy0)
        bx0, bx1 = sx0 + 0.8 * px, sx0 + 0.8 * px + 1.4 * lpx
        n = 64
        vals = np.linspace(hi, lo, n)
        cols = _ramp(vals, lo, hi, worse == "low")
        for k in range(n):
            c = "#{:02x}{:02x}{:02x}".format(*tuple(int(v) for v in cols[k]))
            canvas.rect((bx0, y + k * bar_h / n, bx1, y + (k + 1) * bar_h / n + 0.6), fill=c)
        canvas.rect((bx0, y, bx1, y + bar_h), outline=INK, width=0.8)
        for k, v in enumerate(np.linspace(hi, lo, 5)):
            yy = y + k * bar_h / 4
            canvas.line([(bx1, yy), (bx1 + 4, yy)], fill=INK, width=1.0)
            canvas.text(bx1 + 7, yy, format_quantity(v, "dimensionless"), lpx, anchor="lm")
        y += bar_h + 1.2 * lpx
        y = write(y, "Worst elements (ringed)", bold=True) + 0.2 * lpx
        key = [line for text in ("Solid ring: on the surface seen here.", "Dashed ring: inside or hidden, at its projected place.")
               for line in canvas.wrap(text, FONT_MIN_PX - 1, side_width)] if worst_info else []
        bottom = sy1 - 1.35 * (FONT_MIN_PX - 1) * len(key) - 0.5 * px
        for k, w in enumerate(worst_info):
            line = f"{w['rank']}. el. {w['element']}: {format_quantity(w['quality'], 'dimensionless')}"
            line += "" if w["on_surface_in_view"] else " (inside)"
            more = f"... {len(worst_info) - k} more in the returned data"
            room = [line] if k == len(worst_info) - 1 else [line, more]
            if y + 1.3 * lpx * sum(len(canvas.wrap(text, lpx, side_width)) for text in room) > bottom:
                write(y, more, fill=INK_SECONDARY)
                side_lines.append(more)
                break
            y = write(y, line)
            side_lines.append(line)
        for k, line in enumerate(key):
            canvas.text(sx0 + 0.6 * px, bottom + 1.35 * (FONT_MIN_PX - 1) * k, line, FONT_MIN_PX - 1, fill=INK_SECONDARY)
    else:
        for line in ("Element size", "(mean edge length)", f"min {format_quantity(sizes.min(), 'length')}",
                     f"median {format_quantity(float(np.median(sizes)), 'length')}", f"max {format_quantity(sizes.max(), 'length')}"):
            canvas.text(sx0 + 0.6 * px, y, line, lpx, bold=line == "Element size")
            side_lines.append(line)
            y += 1.4 * lpx
    notes = [f"Element size (mean edge length): min {format_quantity(sizes.min(), 'length')}, median "
             f"{format_quantity(float(np.median(sizes)), 'length')}, max {format_quantity(sizes.max(), 'length')}; "
             f"{mesh.n_tris:,} surface triangles; {len(np.unique(mesh.tri_face))} CAD faces; view "
             f"{describe_direction(cam.direction)}."]
    _, note_lines = _layout(canvas, px, notes, side_w)
    _draw_notes(canvas, lay, _cut(note_lines, _note_room(lay, px)), px)
    _draw_title(canvas, lay, title, px)
    canvas.save(path)
    stats = {"n_tets": mesh.n_tets, "n_nodes": mesh.n_nodes, "n_dof": mesh.n_dof, "n_tris": mesh.n_tris,
             "size_min": float(sizes.min()), "size_median": float(np.median(sizes)), "size_max": float(sizes.max()),
             "curved": surf.curved, "worst": worst_info}
    if q is not None:
        stats.update(quality_min=float(np.nanmin(q)), quality_max=float(np.nanmax(q)), quality_median=float(np.nanmedian(q)))
    vinfo = ViewInfo(name=cam.name, direction=tuple(float(c) for c in cam.direction), up=tuple(float(c) for c in cam.up),
                     region=lay.view, face_pixels={}, subpixel=[], hidden=[], labels=[], unlabelled=[])
    colours = {} if q is None else {"unit": "1", "value_range": (lo, hi), "display_range": (lo, hi), "colormap": "quality",
                                    "data_range": (stats["quality_min"], stats["quality_max"])}
    return RenderInfo(path=str(path), kind="mesh", width=W, height=H, title=title, views=[vinfo], cameras=[cam.record()],
                      legend=[title, *side_lines, *note_lines], seconds=time.perf_counter() - t0, data=stats, **colours)
