"""Flight harness probe (tools/flight_sim.py --probe): how much of the view is a floor level standing off the surface
toward the camera, a slab over everything finer (what the pilot sees as a raised floor, or the floor gone one flat
color). A level's bars are flat pieces cut for the drone's height when it was built; on a curved or twisted face, a
piece cut for a drone far higher lies off the surface by more of the drone's height than the layers are apart, and
then by more than the height itself.

Every SLAB_EVERY frames, a grid of rays from the drone camera (SLAB_GRID across) into the scene as Blender shows it,
pushes included (the scene's own ray cast: 3D parts in front count as what they are). A ray whose first hit is a floor
level, at a point more than SLAB_OFF of its distance from the camera off the surface (the point taken back by the
level's push), shows a slab. SLAB lines: the share of the view's rays, by level, with how far off the worst is, and
the corners of the face hit most and a sample of its level's vertices, each one's height off the surface in drone
heights: the far ones on the surface and the near ones up is a piece cut too long for a drone this near, all of them up
is a level put in the wrong place; the end: the mean and the worst. With SLAB_OUT, a folder, the view is saved there
for every sample over 5%. Nothing is settled or built, so the flight is the pilot's: fly it --realtime, diving
(tools/dive_back_plan.py). tools/probes/layer_order.py counts a coarser layer over a finer one only where they're on
one sheet (within 1% of the distance), which a slab this far up is not."""

import importlib
import os
from collections import Counter

import numpy as np

EVERY = int(os.environ.get("SLAB_EVERY", "30"))
GRID = int(os.environ.get("SLAB_GRID", "24"))
OFF = float(os.environ.get("SLAB_OFF", "0.02"))
OUT = os.environ.get("SLAB_OUT")
VERTICES = 240
FROM = 1.0
ROWS = []


def frame(t, number, m, scene):
    if number % EVERY or t < FROM:
        return
    import bpy
    package = m.__name__.rpartition(".")[0]
    surface = importlib.import_module(package + ".surface")
    ss = importlib.import_module(package + ".surface_substitution")
    obj = next(iter(surface.surface_objects(scene)), None)
    drawn = ss._drawn.get(obj.name) if obj is not None else None
    if drawn is None:
        return
    levels = {level_obj.name: d for d, (level_obj, _shown) in drawn.levels.items() if level_obj is not None}
    camera = m.drone_camera
    depsgraph = bpy.context.evaluated_depsgraph_get()
    top_right, _bottom_right, bottom_left, top_left = camera.data.view_frame(scene=scene)
    turn = camera.matrix_world.to_3x3()
    origin = camera.matrix_world.translation.copy()
    rows = max(1, GRID * scene.render.resolution_y // scene.render.resolution_x)
    slabs, worst, faces_hit = Counter(), {}, {}

    def over(point, push):
        """A world point of a level pushed by push: how far it is off the surface (world units), and its distance from
        the camera, as built"""
        away = (point - origin) / (1.0 + push)
        return float(np.linalg.norm(surface.surface_vector(obj, origin + away))), away.length

    for i in range(GRID):
        for j in range(rows):
            point = (top_left + (top_right - top_left) * ((i + 0.5) / GRID)
                     + (bottom_left - top_left) * ((j + 0.5) / rows))
            hit, location, _normal, index, hit_obj, matrix = scene.ray_cast(depsgraph, origin,
                                                                            (turn @ point).normalized())
            if not hit or hit_obj.name not in levels:
                continue
            # The point as built (its level's push scales it about the camera), and how far off the surface it is
            up, distance = over(location, hit_obj.get("sub_push", 0.0))
            if up / distance > OFF:
                slabs[hit_obj.name] += 1
                worst[hit_obj.name] = max(worst.get(hit_obj.name, 0.0), up / distance)
                faces, _matrix = faces_hit.setdefault(hit_obj.name, (Counter(), matrix.copy()))
                faces[index] += 1
    share = sum(slabs.values()) / (GRID * rows)
    ROWS.append((t, number, share))
    if not slabs:
        return
    height = max(float(np.linalg.norm(surface.surface_vector(obj, origin))), 1e-300)
    # The face hit most, of the level seen most: its corners off the surface, and how far across it is
    name = slabs.most_common(1)[0][0]
    faces, matrix = faces_hit[name]
    mesh = bpy.data.objects[name].data
    polygon = mesh.polygons[faces.most_common(1)[0][0]]
    corners = [matrix @ mesh.vertices[v].co for v in polygon.vertices]
    push = bpy.data.objects[name].get("sub_push", 0.0)
    ups = [over(c, push)[0] / height for c in corners]
    across = max((a - b).length for a in corners for b in corners) / (1.0 + push) / height
    # ... and that level's vertices (a sample), nearest the camera to farthest: each one's distance and height off the
    # surface, in drone heights (the far ones on the surface: one long piece; all of them up: the level misplaced)
    vertices = mesh.vertices
    sample = [over(matrix @ vertices[int(k)].co, push)
              for k in np.linspace(0, len(vertices) - 1, min(len(vertices), VERTICES)).astype(int)]
    sample.sort(key=lambda row: row[1])
    spread = [sample[int(k)] for k in np.linspace(0, len(sample) - 1, min(len(sample), 8)).astype(int)]
    spread = ", ".join(f"{d / height:.3g}: {up / height:.3g}" for up, d in spread)
    who = "; ".join(f"level {levels[level]} {100 * count / (GRID * rows):.0f}% (up to {100 * worst[level]:.0f}% of its "
                    f"distance off)" for level, count in slabs.most_common(4))
    print(f"SLAB t={t:.2f} f{number}: {100 * share:.1f}% of the view, at depth {surface.depth(obj[surface.STATE])}: "
          f"{who}. The face hit most: {across:.3g} drone heights across, its corners "
          f"{', '.join(f'{u:.3g}' for u in ups)} heights off the surface. Its level's vertices ({len(vertices)}), "
          f"distance: height off the surface: {spread}", flush=True)
    if OUT and share > 0.05:
        scene.render.filepath = os.path.join(OUT, f"slab_{number:05d}.png")
        bpy.ops.render.render(write_still=True)


def report(out):
    if not ROWS:
        print("SLAB no samples", flush=True)
        return
    shares = np.array([r[2] for r in ROWS])
    worst = ROWS[int(np.argmax(shares))]
    print(f"SLAB {len(ROWS)} samples: a slab in {100 * (shares > 0).mean():.0f}% of them, over 5% of the view in "
          f"{100 * (shares > 0.05).mean():.0f}%, mean {100 * shares.mean():.2f}%, worst {100 * worst[2]:.1f}% at "
          f"t={worst[0]:.2f} (f{worst[1]})", flush=True)
