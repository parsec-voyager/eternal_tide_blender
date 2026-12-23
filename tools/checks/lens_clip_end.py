"""Lens Clip held with an object past the camera's clip end: does the clip start stay short of it? Flown headless with
tools/flight_sim.py at a cube 200 m away with a clip end of 50, Bounded on, a few seconds.

    python3 tools/checks/lens_clip_end.py [scene.blend]      (BLENDER=<path>: another Blender than the Mac's)

The scene is zoom_release.py's (nothing is saved to it). Lens Clip is held out for 3 s, then in for 3 s: the clip start
must stop short of the clip end (it went on toward the cube, to 200, and nothing was drawn), over nine tenths of it,
and come back. Prints LENS CLIP END PASS or FAIL.
"""
import json
import os
import re
import subprocess
import sys
import tempfile

from zoom_release import BLENDER, FLIGHT_SIM, SCENE

CLIP = (0.5, 50.0)

# The lens clip control on an axis of its own (the orbit switch's), in a copy of the scene
MAKE_SCENE = """
import bpy
axes = bpy.context.scene.control_axes
axes.lens_clip, axes.zoom, axes.orbit = "4", "none", "none"
bpy.ops.wm.save_as_mainfile(filepath={path!r})
"""

# Each tick's clip start and end
PROBE = """
import importlib

def setup(m):
    controls = importlib.import_module(m.__package__ + ".controls")
    real = controls.convert

    def convert(raw, scene):
        lens = scene.camera.data
        print("TICK", lens.clip_start, lens.clip_end)
        return real(raw, scene)

    controls.convert = convert
"""

PLAN = {
    "start": {"location": [0.0, -145.0, 0.0], "look_at": [0.0, 60.0, 0.0], "scale": 1.0, "clip": CLIP,
              "click_select": "Target"},
    "settings": {"auto_scale": False, "bounded": True, "loop": False},
    "duration": 6.2,
    "sticks": [{"t": 0.0, "click": 0.0, "throttle": 0.0, "lens_clip": 0.0}, {"t": 0.02, "click": 1.0},
               {"t": 0.05, "lens_clip": 1.0}, {"t": 3.05, "lens_clip": 1.0}, {"t": 3.051, "lens_clip": -1.0}],
}


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else SCENE
    with tempfile.TemporaryDirectory() as work:
        at = lambda name: os.path.join(work, name)  # noqa: E731
        for name, text in (("scene.py", MAKE_SCENE.format(path=at("lens.blend"))), ("probe.py", PROBE),
                           ("plan.json", json.dumps(PLAN))):
            with open(at(name), "w") as f:
                f.write(text)
        subprocess.run([BLENDER, "-b", source, "--python-exit-code", "1", "--python", at("scene.py")], check=True,
                       capture_output=True)
        run = subprocess.run([BLENDER, "-b", at("lens.blend"), "--python-exit-code", "1", "--python", FLIGHT_SIM, "--",
                              at("plan.json"), "--out", at("out"), "--every", "100000", "--timing", "--addon",
                              "working", "--probe", at("probe.py")], capture_output=True, text=True)
    ticks = [tuple(map(float, line.split()[1:])) for line in re.findall(r"^TICK .*$", run.stdout, re.M)]
    if run.returncode or len(ticks) < 100:
        sys.exit(f"{run.stdout[-2000:]}{run.stderr[-2000:]}\nLENS CLIP END FAIL: it didn't fly")
    most = max(start / end for start, end in ticks)
    back = ticks[-1][0]
    ok = 0.9 < most < 1.0 and back < 0.5 * CLIP[1]
    print(f"LENS CLIP END {'PASS' if ok else 'FAIL'}: the clip start got to {most:.3f} of the clip end, "
          f"and came back to {back:.2f} m")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
