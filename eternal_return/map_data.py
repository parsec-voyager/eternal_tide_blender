"""A surface map's data as the engine takes it (the core's SurfaceMap): the mesh as Blender has it, the map's settings,
its design and its 3D frames' pieces. The engine works the rest out from these (eternal_return_surface's complete.rs,
which says what each part is): each face's stretch and the ball round it, its smooth surface, the design's bars, the
constants everything's built by. The Godot game's map files hold all of it written out (whole(), for
tools/export_map.py).

A mesh for a substitution rule (surface.SUBSTITUTION_RULES) has its faces labeled, either way:
- a rhomb mesh's (Penrose): the face attribute KIND (THIN or THICK), each quad's loop (B, A, C, A') a Penrose rhomb
- any rule's: each corner's place in the tiling's plane (corner attributes IDEAL + "0" to "3": a ring point in level 0's
  units) and each face's level 0 tile (face attributes TILE + "kind", "rot", "mirror", "tau_0" to "tau_3", in the same
  plane), the face a piece of it: a triangle, or a quad that's a parallelogram there, its first side a tile edge (unit
  length, along a power of zeta) and counterclockwise, or a face of more sides, all of them tile edges (a whole tile,
  which the engine cuts into triangles). The tile is drawn cut to the face, so a tile split into faces any way is drawn
  whole, and two tiles' faces meet edge to edge. A Darb-i Imam decagon or hexagon can be rhombs, a bowtie triangles; and any two girih tiles join seamlessly at a fold (each tile edge is a mirror line of everything drawn
  across it, at every depth: checked exactly to depth 3).
"""

import json

import numpy as np

# The engine in Rust (the eternal_return_core wheel's, which the add-on ships)
from eternal_return_core import _native

from . import parts
from . import surface
from . import surface_substitution as ss

KIND = "rhomb_kind"
THIN, THICK = 0, 1
IDEAL = "ideal_"
TILE = "tile_"


def column(attribute):
    """A whole number attribute's values, in the order of its faces or corners"""
    values = np.empty(len(attribute.data), dtype=np.int32)
    attribute.data.foreach_get("value", values)
    return values


def labels(mesh):
    """A labeled mesh's faces: {"rhomb_kind": each face's} or {"ideal": each face's corners' ring points, in a row,
    "tiles": each face's [kind, rot, mirror, tau's four]}"""
    attributes = mesh.attributes
    if attributes.get(KIND) is not None:
        return {"rhomb_kind": column(attributes[KIND]).tolist()}
    if attributes.get(TILE + "kind") is None:
        raise ValueError(f"{mesh.name} has neither {KIND} nor {TILE}kind: its faces aren't labeled")
    ideal = np.stack([column(attributes[IDEAL + str(j)]) for j in range(4)], axis=1)
    names = ("kind", "rot", "mirror", "tau_0", "tau_1", "tau_2", "tau_3")
    return {"ideal": [ideal[p.loop_start:p.loop_start + p.loop_total].ravel().tolist() for p in mesh.polygons],
            "tiles": np.stack([column(attributes[TILE + name]) for name in names], axis=1).tolist()}


def frames_of(obj):
    """The map's 3D frames (parts.py), or None: its settings (with parts.DEFAULTS for those it leaves out) and its
    pieces (their solids' polygons, axes, extents, open caps and colors, by kind)"""
    settings = obj.get(parts.PROPERTY)
    if settings is None:
        return None
    plain = json.loads(json.dumps(settings.to_dict() if hasattr(settings, "to_dict") else dict(settings),
                                  default=parts._plain))
    fade = plain.get("fade", parts.DEFAULTS["fade"])
    return {
        "settings": {**{k: float(parts.setting(plain, k)) for k in ("first_level", "build", "ahead", "margin", "fine",
                                                                    "exact_from", "window", "count")},
                     "fade": [float(f) for f in fade] if fade else None},
        "pieces": parts.pieces_of(plain),
    }


def surface_map(obj):
    """The map's data, plain JSON values"""
    mesh = surface.source_mesh(obj)
    positions = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", positions)
    data = {
        "mesh": {"chart": surface.setting(obj, "chart"), "corners": [list(p.vertices) for p in mesh.polygons],
                 "positions": positions.astype(np.float64).tolist()},
        "world": {"text": obj[surface.STATE], "rho": float(surface.setting(obj, "rho")), "k": surface.factor(obj)},
        "settings": {**{name: float(ss.setting(obj, name)) for name in ("focal", "half_width", "outline", "radius",
                                                                      "min_bar_px")},
                     "window": float(surface.setting(obj, "window")),
                     "fade": [float(px) for px in (ss.setting(obj, "fade") or [])[:2]]},
        "frames": frames_of(obj),
    }
    outline = float(ss.setting(obj, "outline"))
    if surface.is_substitution(obj):
        data.update(rule={"name": surface.setting(obj, "rule")}, faces=labels(mesh),
                    motif={"style": str(ss.setting(obj, "style")), "half_width": float(ss.setting(obj, "half_width")),
                           "outline": outline})
    else:
        data["motif"] = {"outline": outline, "strips": list(ss.setting(obj, "strips") or []),
                         "pieces": [{"uv": [float(u) for u in piece["uv"]], "paint": piece["paint"]}
                                    for piece in ss.pieces_of(obj)]}
    return data


def whole(obj):
    """The map's data with all the engine works out of it written out, as JSON text"""
    return _native.surface_map_file(json.dumps(surface_map(obj)))
