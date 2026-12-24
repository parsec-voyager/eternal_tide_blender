"""The smooth surfaces' check: the engine's (the core's SurfaceMap: its crates/engine/src/smooth.rs, whose own tests
check its splits, steps and derivatives) on meshes Blender makes, against Blender's own subdivision surface. Run in a
background Blender, from the repo,

    Blender -b --factory-startup --python tools/checks/subdivision_check.py [-- name ...]

Each mesh is made from Blender's primitives (nothing of ~/blender_tests is needed): PASS or FAIL a line, with the
numbers; the exit status is the number of failures. Names (all by default):

- cube: Catmull-Clark, corners of 3 faces (every face irregular)
- torus: Catmull-Clark, every corner of 4 (every face regular)
- cylinder: Catmull-Clark, open at both ends (the rim's B-spline)
- ico, tetra, octa: Loop (Warren's weights), corners of 5, 3 and 4 triangles
- trigrid: Loop, an open grid of triangles, bent
- uvsphere: Stam-Loop, quads with triangle fans at the poles (borders between quads and triangles)
- monkey: Stam-Loop, Suzanne: open eye holes and a corner of two quads on two edges (her chin)
- caps, cone: Catmull-Clark, faces of 12 and 7 sides beside quads and triangles (flown in a quad at each corner of
  every face)

What's checked on each:
- corners: each face's corners where the vertices' limit points are (layout.surface_points(), what places a new map)
- edges: two faces' points along the side they share, the same
- opensubdiv (Catmull-Clark only): the surface's points against Blender's subdivision surface's limit (OpenSubdiv),
  level 5
"""

import importlib
import os
import sys
import time
import types

import bpy
import numpy as np

REPO = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "eternal_return")
package = types.ModuleType("er_checks")
package.__path__ = [REPO]
sys.modules["er_checks"] = package
layout = importlib.import_module("er_checks.layout")
surface = importlib.import_module("er_checks.surface")

MESHES = ("cube", "torus", "cylinder", "ico", "tetra", "octa", "trigrid", "uvsphere", "monkey", "caps",
          "cone")
CHARTS = {"cube": "catmull_clark", "torus": "catmull_clark", "cylinder": "catmull_clark", "ico": "loop",
          "tetra": "loop", "octa": "loop", "trigrid": "loop", "uvsphere": "stam_loop", "monkey": "stam_loop",
          "caps": "catmull_clark", "cone": "catmull_clark"}
# The corners' places in a face's own parameters, in its corners' order, by its sides
CORNERS = {4: np.array([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]),
           3: np.array([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])}
failures = []


def report(name, check, ok, text):
    print(f"{'PASS' if ok else 'FAIL'} {name} {check}: {text}")
    sys.stdout.flush()
    if not ok:
        failures.append((name, check))


def made(name):
    """The mesh's Blender object, about 20 units across"""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    if name == "cube":
        bpy.ops.mesh.primitive_cube_add(size=20.0)
    elif name == "torus":
        bpy.ops.mesh.primitive_torus_add(major_segments=16, minor_segments=8, major_radius=10.0, minor_radius=4.0)
    elif name == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=10.0, depth=20.0, end_fill_type='NOTHING')
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.subdivide(number_cuts=2)
        bpy.ops.object.mode_set(mode='OBJECT')
    elif name == "caps":
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=10.0, depth=20.0)
    elif name == "cone":
        bpy.ops.mesh.primitive_cone_add(vertices=7, radius1=10.0, depth=20.0)
    elif name == "ico":
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=10.0)
    elif name in ("tetra", "octa"):
        if name == "tetra":
            verts = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
            faces = [(0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2)]
        else:
            verts = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
            faces = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([tuple(10.0 * c for c in v) for v in verts], [], faces)
        mesh.update()
        bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, mesh))
        bpy.context.view_layer.objects.active = bpy.data.objects[name]
    elif name == "trigrid":
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=7, y_subdivisions=7, size=20.0)
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.quads_convert_to_tris()
        bpy.ops.object.mode_set(mode='OBJECT')
        for v in bpy.context.object.data.vertices:
            v.co.z = 0.02 * (v.co.x ** 2 - 0.5 * v.co.y ** 2)
    elif name == "uvsphere":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=10.0)
    elif name == "monkey":
        bpy.ops.mesh.primitive_monkey_add(size=20.0)
    return bpy.context.view_layer.objects.active


def flown(obj, chart):
    """The engine's map of the object's mesh, as the add-on makes it (surface.flown_of())"""
    empty = bpy.data.objects.new(obj.name + ".map", None)
    bpy.context.scene.collection.objects.link(empty)
    empty[surface.PROPERTY] = {"chart": chart}
    empty[surface.SOURCE] = obj
    empty[surface.STATE] = surface.top_state(0)
    return surface.flown_of(empty)


def points(flown_map, faces, places):
    """The surface's points at places (n, 2) in faces (n,)"""
    places = np.asarray(places, dtype=np.float64)
    found = flown_map.points(np.asarray(faces, dtype=np.int64), places[:, 0].copy(), places[:, 1].copy())
    return np.frombuffer(found).reshape(-1, 3)


def cut(mesh):
    """Whether the mesh is flown in a quad at each corner of its faces, not its faces"""
    return any(len(p.vertices) > 4 for p in mesh.polygons)


def check_corners(name, mesh, flown_map, size):
    limits = layout.surface_points(mesh, CHARTS[name])
    faces = [p.index for p in mesh.polygons for _ in p.vertices]
    if cut(mesh):
        # (each corner's own quad starts at it)
        faces, places = range(len(faces)), np.zeros((len(faces), 2))
    else:
        places = np.concatenate([CORNERS[len(p.vertices)] for p in mesh.polygons])
    vertices = [v for p in mesh.polygons for v in p.vertices]
    worst = float(np.abs(points(flown_map, faces, places) - limits[vertices]).max())
    # (the quads' own points are kept as float32)
    report(name, "corners", worst < (1e-7 if cut(mesh) else 1e-9) * size, f"{len(faces)} corners, worst {worst:.3g} (size {size:.3g})")


def check_edges(name, mesh, flown_map, size):
    sides = {}
    for p in mesh.polygons:
        count = len(p.vertices)
        for k in range(count):
            a, b = p.vertices[k], p.vertices[(k + 1) % count]
            sides.setdefault((min(a, b), max(a, b)), []).append(
                (p.index, *(CORNERS[count][[k, (k + 1) % count]] if a < b else
                            CORNERS[count][[(k + 1) % count, k]])))
    shared = [s for s in sides.values() if len(s) == 2]
    along = np.arange(17)[:, None] / 16
    found = [points(flown_map, np.repeat([s[side][0] for s in shared], len(along)),
                    np.concatenate([s[side][1] + along * (s[side][2] - s[side][1]) for s in shared])) for side in (0, 1)]
    worst = float(np.abs(found[0] - found[1]).max())
    report(name, "edges", worst < 1e-9 * size, f"{len(shared)} shared sides, worst {worst:.3g} (size {size:.3g})")


def check_opensubdiv(name, obj, flown_map):
    modifier = obj.modifiers.new("subdivision", 'SUBSURF')
    modifier.levels, modifier.use_limit_surface, modifier.quality = 5, True, 6
    modifier.boundary_smooth = 'ALL'
    V = np.array([v.co for v in obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices])
    obj.modifiers.remove(modifier)
    size = float(np.ptp(V, axis=0).max())
    rng = np.random.default_rng(0)
    # (a cut face's quads are Blender's first level: 16 of the fifth's to a side, not 32)
    count, steps = (len(obj.data.loops), 16) if cut(obj.data) else (len(obj.data.polygons), 32)
    faces = rng.integers(count, size=300)
    found = points(flown_map, faces, rng.integers(steps + 1, size=(300, 2)) / steps)
    worst = max(float(np.linalg.norm(V - p, axis=1).min()) for p in found)
    # (OpenSubdiv's points are float32: some 1e-7 of the size)
    report(name, "opensubdiv", worst < 1e-5 * size, f"worst {worst:.3g} off its level-5 limit (size {size:.3g})")


def main():
    names = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    for name in names or MESHES:
        start = time.perf_counter()
        obj = made(name)
        mesh = obj.data
        size = float(np.ptp(layout.points_of(mesh), axis=0).max())
        flown_map = flown(obj, CHARTS[name])
        print(f"---- {name}: {len(mesh.polygons)} faces, {CHARTS[name]}")
        check_corners(name, mesh, flown_map, size)
        if not cut(mesh):
            check_edges(name, mesh, flown_map, size)
        if CHARTS[name] == "catmull_clark":
            check_opensubdiv(name, obj, flown_map)
        print(f"     ({time.perf_counter() - start:.1f} s)")
    print(f"{len(failures)} failed" + (": " + ", ".join(f"{n} {c}" for n, c in failures) if failures else ""))
    sys.stdout.flush()
    os._exit(len(failures))


main()
