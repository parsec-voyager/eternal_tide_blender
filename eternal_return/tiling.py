"""Mesh helpers the surface maps' floors and levels (surface.py, surface_substitution.py) and the 3D parts (parts.py)
share: a piece extruded into a solid (solid_faces()), and a mesh written straight into Blender's attribute arrays: the
engine's, as it laid them out (write_laid()), or faces given here (write_mesh()).
"""

import numpy as np

# The engine in Rust (the eternal_return_core wheel's): the add-on ships the wheel it needs, so every function it calls
# is there
from eternal_return_core import _native


def solid_faces(polygon, axes="xy", low=0.0, high=1.0, open_faces=()):
    """A piece's faces in its own units, for a mesh of its own (parts.py instances them): a simple polygon of any shape
    (an arch's outline too), its corners in the two axes named (e.g. "xz" for an outline standing up), extruded along
    the third from low to high: its sides, and its caps unless open ("-y", "+y" and so on), wound to face out whichever
    way the polygon was given. As (corners (n, 3), corners per face (m,))."""
    a, b = ("xyz".index(axes[0]), "xyz".index(axes[1]))
    k = 3 - a - b
    polygon = np.asarray(polygon, dtype=float)
    area = np.sum(polygon[:, 0] * np.roll(polygon[:, 1], -1) - np.roll(polygon[:, 0], -1) * polygon[:, 1])
    # Counterclockwise looking down the extrusion axis, so its sides face out and its high cap up it
    if (area < 0) == ((a, b, k) in ((0, 1, 2), (1, 2, 0), (2, 0, 1))):
        polygon = polygon[::-1]
    count = len(polygon)
    rings = np.zeros((2, count, 3))
    rings[:, :, a], rings[:, :, b] = polygon[:, 0], polygon[:, 1]
    rings[0, :, k], rings[1, :, k] = low, high
    following = np.roll(np.arange(count), -1)
    sides = np.stack([rings[0], rings[0][following], rings[1][following], rings[1]], axis=1).reshape(-1, 3)
    corners, sizes = [sides], [np.full(count, 4)]
    axis = "xyz"[k]
    if "+" + axis not in open_faces:
        corners.append(rings[1])
        sizes.append([count])
    if "-" + axis not in open_faces:
        corners.append(rings[0][::-1])
        sizes.append([count])
    return np.concatenate(corners), np.concatenate(sizes).astype(np.int64)


def write_mesh(obj, corners, sizes, colors):
    """obj's mesh as faces, each with its own corners (a face's in a row, sizes how many each has, three at least),
    colored by face (RGBA)"""
    topology = _native.face_topology(np.ascontiguousarray(sizes, dtype=np.int64), False)
    colors = np.repeat(np.asarray(colors, dtype=np.float32).reshape(-1, 4), sizes, axis=0)
    write_laid(obj, (len(corners), np.asarray(corners, dtype=np.float32).tobytes(), *topology), colors.tobytes())


def write_laid(obj, laid, colors):
    """obj's mesh as the core laid it out (Rust: laid.rs; None: emptied), each face with its own corners: how many
    vertices, and as bytes their places, each face corner's vertex, each face's first corner, the edges and each face
    corner's edge; and colors, each vertex's (float32 RGBA, as bytes), by "Col", which Solid mode shows.

    Everything goes straight into the mesh's attribute arrays, and the faces get only their starts (each face's corner
    count follows from the next one's start): through vertices.co, loops.vertex_index and loop_total, a girih level of
    10k faces took 6.9 ms, which a dive spent some 30 times a second, and 1.4 ms this way, the same mesh.

    What Blender does with a written mesh before it's drawn is kept short too (a tenth of the main thread in a dive,
    with some 20 levels written a second):
    - The faces are flat ("sharp_face"): each has its own corners, so it looks the same, but for a smooth mesh Blender
      works out every vertex's normal (and which faces meet at it, for that).
    - Convex faces of five corners and more come as quadrilaterals (and a triangle, for an odd one) fanned from their
      first corner, sharing its corners: Blender cuts a polygon of five corners or more into triangles by a general
      method (for any outline), ten times the work of a quadrilateral's.
    - "Col" is a color per vertex, so the colors don't depend on how the faces are cut.
    - The edges are given: a mesh written with faces and no edges has Mesh.update() work them out, more than half of a
      floor level's write (4.6 ms of 8.3 for one of 330,000 corners)."""
    mesh = obj.data
    mesh.clear_geometry()
    count = 0 if laid is None else laid[0]
    if count:
        places, corner_vert, face_starts, edges, corner_edge = (
            np.frombuffer(array, dtype=kind) for array, kind in zip(laid[1:], (np.float32,) + 4 * (np.int32,)))
        mesh.vertices.add(count)
        mesh.loops.add(len(corner_vert))
        mesh.polygons.add(len(face_starts))
        mesh.edges.add(len(edges) // 2)
        mesh.attributes["position"].data.foreach_set("vector", places)
        mesh.attributes[".corner_vert"].data.foreach_set("value", corner_vert)
        mesh.attributes[".edge_verts"].data.foreach_set("value", edges)
        mesh.attributes[".corner_edge"].data.foreach_set("value", corner_edge)
        # As a memoryview: given a numpy array, polygons' foreach_set takes it number by number (3.9 ms for a floor level
        # of 84,000 faces, against 1.5); the attributes' take numpy's as fast either way
        mesh.polygons.foreach_set("loop_start", memoryview(face_starts))
        sharp = mesh.attributes.get("sharp_face") or mesh.attributes.new("sharp_face", 'BOOLEAN', 'FACE')
        sharp.data.foreach_set("value", np.ones(len(face_starts), dtype=bool))
    attribute = mesh.color_attributes.get("Col") or mesh.color_attributes.new("Col", 'FLOAT_COLOR', 'POINT')
    if count:
        attribute.data.foreach_set("color", np.frombuffer(colors, dtype=np.float32))
    mesh.color_attributes.active_color = attribute
    mesh.color_attributes.render_color_index = 0
    mesh.update()


def write_colors(obj, colors):
    """obj's vertices' colors alone (float32 RGBA, as bytes: write_laid()'s), its mesh as it is"""
    attribute = obj.data.color_attributes.get("Col")
    if attribute is not None and len(attribute.data):
        attribute.data.foreach_set("color", np.frombuffer(colors, dtype=np.float32))
        obj.data.update()
