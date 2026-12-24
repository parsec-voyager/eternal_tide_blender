"""Make the Penrose surface maps' source meshes (rhomb meshes: faces (B, A, C, A') counterclockwise from outside, each
with its kind), saved as JSON for the Blender build script (whose Python has no scipy for the conformal maps):
    ~/blender_tests/penrose_surface/venv/bin/python tools/map_builds/generate_meshes.py [sphere|torus|cc_<mesh> ...]
into ~/blender_tests/penrose_surface/, as rhomb_<name>.json:
- sphere: the conformal Penrose sphere (two wheels glued rim to rim), the wheel split 5 times, radius 16
- torus: the Penrose torus (the decagonal ring, hole 1/phi^2, glued to its mirror image), split 3 times, ring
  radius 40 (the tube's radius follows from the conformal map: 0.2915 of it)
- cc_<mesh>: any mesh by penrose_cc (a thick rhomb per face corner): the surface test maps' ico, monkey and torus"""
import json
import os
import sys

import numpy as np

import rhomb_mesh as RM

FOLDER = os.path.expanduser("~/blender_tests/penrose_surface")


def save(mesh, name, extra=None):
    data = {"verts": np.asarray(mesh.verts).tolist(), "quads": [list(map(int, q)) for q in mesh.quads],
            "kinds": [int(k) for k in mesh.types], "cones": {str(k): v for k, v in mesh.cone_angles().items()
                                                              if round(v) != 360}}
    data.update(extra or {})
    json.dump(data, open(os.path.join(FOLDER, f"rhomb_{name}.json"), "w"))
    print(f"rhomb_{name}.json: {len(mesh.quads)} rhombs, {len(data['cones'])} special points, labels "
          f"{'agree' if mesh.check_labels() == 0 else 'DISAGREE'}")


if __name__ == "__main__":
    which = sys.argv[1:] or ["sphere", "torus", "cc_ico", "cc_monkey", "cc_torus"]
    for w in which:
        if w == "sphere":
            save(RM.pillow(5, R=16.0), w)
        elif w == "torus":
            mesh = RM.ring(1, 3, R=40.0)
            save(mesh, w, {"R": mesh.torus[0], "r": float(mesh.torus[1]), "q": float(mesh.torus[2])})
        elif w.startswith("cc_"):
            d = json.load(open(os.path.join(FOLDER, f"mesh_{w[3:]}.json")))
            save(RM.penrose_cc(d["verts"], d["faces"], w), w)
