"""Test fractal.py's incremental level objects against building from scratch: walk the eye around (toward and away from
the fractal, sideways, with diving and climbing loops and recenters, the way the add-on does them), and every few steps
compare what the level objects draw (the shapes the geometry nodes would make, worked out like fractal.drawn()) with
what a full rebuild at the same spot draws. Any difference is a pop in flight.

Usage: Blender -b <map.blend> --python test_levels.py -- <map object> [steps] [seed]
"""
import bpy
import math
import os
import random
import sys
from fractions import Fraction

import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))    # the repo
from eternal_return import fractal, endless  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
obj = bpy.data.objects[args[0]]
steps = int(args[1]) if len(args) > 1 else 300
rng = random.Random(int(args[2]) if len(args) > 2 else 1)
random.seed(rng.random())
f = int(obj[endless.PROPERTY]["factor"])
step = float(obj[endless.PROPERTY]["step"])


def drawn_shapes(eye):
    """Every shape the level objects draw seen from eye (from the map's origin): (kind, level, cell center in cells
    rounded, scale rounded), as the geometry nodes work it out"""
    lat = fractal.lattice(obj)
    shapes = set()
    for level_obj in fractal.level_objects(obj):
        if fractal.LEVEL not in level_obj or not len(level_obj.data.vertices):
            continue
        level = level_obj[fractal.LEVEL]
        size = float(lat.size(level))
        frame = np.array([float(v) for v in fractal.frame_of(level_obj)])
        mesh = level_obj.data
        points = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", points)
        points = points.reshape(-1, 3).astype(np.float64)
        pc = np.zeros(len(points) * 3, dtype=np.float32)
        mesh.attributes["pc"].data.foreach_get("vector", pc)
        pc = pc.reshape(-1, 3).astype(np.float64)
        local = (eye - frame) / size
        o = fractal.openness(np.linalg.norm(points - local, axis=1), lat.r_in, lat.r_out)
        op = fractal.openness(np.linalg.norm(pc - local, axis=1) / f, lat.r_in, lat.r_out)
        # The cell's center in the level's cells from the level's base, exactly: frame / size + point
        base, into, _ = lat.base(level)
        corner = [int(round(float(Fraction(v) / lat.size(level) + i))) for v, i in zip(fractal.frame_of(level_obj), into)]
        cells = np.round(points - 0.5).astype(np.int64) + np.array(corner)
        for kind, selection, scale in (("closed", (op > 0) & (o <= 0), op if lat.bud else np.ones(len(o))),
                                       ("middle", (o > 0) & (o < 1), 1 - o)):
            for cell, s in zip(cells[selection], scale[selection]):
                shapes.add((kind, level, tuple(cell.tolist()), round(float(s), 3)))
    return shapes


def save_state():
    state = {}
    for level_obj in fractal.level_objects(obj):
        mesh = level_obj.data
        data = {"co": np.zeros(len(mesh.vertices) * 3, dtype=np.float32)}
        mesh.vertices.foreach_get("co", data["co"])
        for name, key, width in (("pc", "vector", 3), ("col", "color", 4), ("pcol", "color", 4)):
            if name in mesh.attributes:
                data[name] = np.zeros(len(mesh.vertices) * width, dtype=np.float32)
                mesh.attributes[name].data.foreach_get(key, data[name])
        state[level_obj.name] = ({k: level_obj[k] for k in (fractal.LEVEL, fractal.FRAME) if k in level_obj},
                                 data, tuple(level_obj.location), tuple(level_obj.scale))
    return state


def restore_state(state):
    for level_obj in fractal.level_objects(obj):
        props, data, location, scale = state[level_obj.name]
        for k in (fractal.LEVEL, fractal.FRAME):
            if k in level_obj:
                del level_obj[k]
        for k, v in props.items():
            level_obj[k] = v
        count = len(data["co"]) // 3
        if count:
            fractal.write_points(level_obj.data, data["co"].reshape(-1, 3), data["pc"].reshape(-1, 3),
                                 data["col"].reshape(-1, 4), data["pcol"].reshape(-1, 4))
        else:
            level_obj.data.clear_geometry()
        level_obj.location, level_obj.scale = location, scale


camera = bpy.data.objects["Drone_Camera"]
eye = fractal.local_point(obj, camera.matrix_world.translation)
fractal.refresh(obj, Vector(eye.tolist()), rebuild=True)
checks = mismatches = loops = recenters = 0
for i in range(steps):
    lat = fractal.lattice(obj)
    point, distance = fractal.visible_distance(obj, eye)
    toward = (point - eye) / max(distance, 1e-12)
    side = np.array([rng.gauss(0, 1) for _ in range(3)])
    side -= side @ toward * toward
    side /= np.linalg.norm(side)
    # Mostly toward the fractal, sometimes away or sideways, by a few percent of the distance, like flying with auto
    # scale (which keeps the scale, and so the speed, in proportion)
    kind = rng.random()
    move = toward * 0.04 if kind < 0.6 else -toward * 0.05 if kind < 0.8 else side * 0.06
    eye = eye + move * distance
    _p, distance = fractal.visible_distance(obj, eye)
    # Loops when the drone's scale would leave the band: keep the distance between 0.98/f and 1 of the start's 8
    if distance < 8.0 * 0.98 / f or distance > 8.0:
        power = 1 if distance < 8.0 * 0.98 / f else -1
        anchor = endless.get_anchor(obj)
        remainder = endless.scale_anchor(obj, float(f) ** power, Vector(eye.tolist()))
        eye = eye * float(f) ** power
        if remainder:
            eye = eye + np.array(remainder)
        loops += 1
    steps_back = endless.recenter_steps(obj, Vector(eye.tolist()))
    if any(steps_back):
        endless.shift_anchor(obj, steps_back)
        eye = eye - np.array(steps_back) * step
        recenters += 1
    fractal.refresh(obj, Vector(eye.tolist()))
    if i % 5 == 0:
        incremental = drawn_shapes(eye)
        state = save_state()
        fractal.refresh(obj, Vector(eye.tolist()), rebuild=True)
        full = drawn_shapes(eye)
        restore_state(state)
        checks += 1
        if incremental != full:
            mismatches += 1
            only_incremental, only_full = incremental - full, full - incremental
            print(f"MISMATCH step {i}: {len(only_incremental)} shapes only incrementally, {len(only_full)} only in a "
                  f"full rebuild, of {len(full)}; e.g. {sorted(only_full)[:3]} / {sorted(only_incremental)[:3]}")
print(f"TEST {obj.name}: {steps} steps, {loops} loops, {recenters} recenters, {checks} checks, {mismatches} mismatches; "
      f"distance now {fractal.visible_distance(obj, eye)[1]:.3f}")
