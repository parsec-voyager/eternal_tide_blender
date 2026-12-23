"""Write flight plans (for tools/flight_sim.py) for an endless fractal map, from where its file starts the drone:
- <shape>_dive.json: click the map, then dive at a point of the fractal itself, tracked exactly (a perfect pilot), for
  as many loops as the flight lasts. The point's digits are random kept ones down to 2^-40 of a level-0 cell (3^-26
  for factor 3), so every loop shows something new, rather than a corner, whose view repeats.
- <shape>_climb.json: click the map, then fly away from the nearest shape, out into ever bigger space.
- <shape>_cruise.json: no click (free flight, scale fixed), straight ahead through the fractal.
- <shape>_dive_fog.json: the dive, rendered with the scene's engine (EEVEE, fog), for a look at it.

Usage: Blender -b <map.blend> --python make_flights.py -- <map object> <shape> <out dir> [--seed N] [--duration S]
"""
import bpy
import json
import os
import random
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))    # the repo
from eternal_return import fractal, endless  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
name, shape, out_dir = args[:3]
seed = int(args[args.index("--seed") + 1]) if "--seed" in args else 1
duration = float(args[args.index("--duration") + 1]) if "--duration" in args else 20.0
rng = random.Random(seed)
obj = bpy.data.objects[name]
camera = bpy.data.objects["Drone_Camera"]
lat = fractal.lattice(obj)
eye = fractal.local_point(obj, camera.matrix_world.translation)
near, distance = fractal.search_near(lat, eye, None)
f = lat.factor

# The alive cell holding the nearest shape, at the level whose cells are about the distance across
level = round(np.log(float(lat.cell) / distance) / np.log(f))
size = lat.size(level)
base, into, _ = lat.base(level)
# The point can be on a cell's boundary (a tetrahedron's corner is on its cube's): the closest live cell around it
guess = [int(np.floor(c / float(size) + float(i))) for c, i in zip(near, into)]
around = [[g + d for g, d in zip(guess, (x, y, z))] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)]
around = [c for c in around if lat.alive([b + v for b, v in zip(base, c)])]
cell = min(around, key=lambda c: float(lat.cube_distance(level, np.array([c]), near)[0]))
# Its corner from the map's origin, exactly, then random kept digits below it
point = [(c - i) * size for c, i in zip(cell, into)]
depth = 40 if f == 2 else 26
for p in range(1, depth + 1):
    digit = rng.choice(lat.kept.tolist())
    point = [v + d * size / Fraction(f) ** p for v, d in zip(point, digit)]
# Exact, as fractions: the harness reads strings exactly (a float holds neither a ternary digit nor 46 bits as decimal)
look_at = [str(v) for v in point]
location = [float(v) for v in eye]
target = np.array([float(v) for v in point])
print(f"start {np.round(eye, 3)}, nearest shape {distance:.3f} away, diving at {np.round(target, 3)} "
      f"({np.linalg.norm(target - eye):.3f} away), level {level}")

clip = [0.1, camera.data.clip_end / camera.data.clip_start * 0.1]
click = [{"t": 0.0, "throttle": 0.0, "click": 0}, {"t": 0.02, "click": 1}]
plans = {
    "dive": {"start": {"relative_to": name, "location": location, "click_at": look_at, "look_at": look_at,
                       "track": True, "scale": 1.0, "clip": clip, "click_select": name},
             "duration": duration,
             "sticks": click + [{"t": 0.5, "throttle": 0.0}, {"t": 1.0, "throttle": 0.5}]},
    "climb": {"start": {"relative_to": name, "location": location, "click_at": look_at,
                        "look_at": [2 * a - b for a, b in zip(location, near.tolist())], "scale": 1.0, "clip": clip,
                        "click_select": name},
              "duration": duration,
              "sticks": click + [{"t": 0.5, "throttle": 0.0}, {"t": 1.0, "throttle": 0.6}]},
    "cruise": {"start": {"relative_to": name, "location": location, "look_at": look_at, "scale": 1.0, "clip": clip},
               "duration": duration / 2,
               "sticks": [{"t": 0.0, "throttle": 0.0}, {"t": 0.5, "throttle": 0.0}, {"t": 1.0, "throttle": 0.4}]},
}
plans["dive_fog"] = plans["dive"]
os.makedirs(out_dir, exist_ok=True)
for kind, plan in plans.items():
    path = os.path.join(out_dir, f"{shape}_{kind}.json")
    with open(path, "w") as file:
        json.dump(plan, file, indent=1)
    print("wrote", path)
