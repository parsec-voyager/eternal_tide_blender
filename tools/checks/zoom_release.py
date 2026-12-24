"""Zoom held and let go with auto scale on: does the drone keep the size it should? Flown headless with tools/flight_sim.py
at a cube 10 wide, about 1 minute.

    python3 tools/checks/zoom_release.py [scene.blend]      (BLENDER=<path>: another Blender than the Mac's)

The scene has the template's drone and a cube named Target, 10 wide, at (0, 60, 0): by default the engine repo's
(tools/record_reference_features.py makes it). Nothing is saved to it. Each case starts so many of the drone's lengths
from the cube's face:
- zoom held without flying, in, out, and in till it's within a quarter of its starting lengths: let go, the drone keeps
  its size (held to a quarter of its starting lengths, it shrank to 0.43 of it in a tick);
- zoom held while flying at the face, in and out: let go, the drone is about as many lengths from the surface as the
  zoom alone leaves it (it was left 18.6 and 11,036 lengths away, for 9.6 and 10.4).
Prints ZOOM RELEASE lines, a case each, then ZOOM RELEASE PASS or FAIL.
"""
import json
import os
import re
import subprocess
import sys
import tempfile

BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")
SCENE = os.path.expanduser("~/blender_tests/features_vectors/features.blend")
FLIGHT_SIM = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "flight_sim.py")

# name: (starting lengths, zoom, seconds it's held, throttle, the case without flying it's held against)
CASES = {
    "still_in": (10.0, -0.2, 1.0, 0.0, None),
    "still_out": (10.0, 0.2, 1.0, 0.0, None),
    "still_close": (10.0, -1.0, 1.45, 0.0, None),
    "flying_in": (10.0, -0.2, 1.0, 1.0, "still_in"),
    "flying_out": (10.0, 0.2, 1.0, 1.0, "still_out"),
}
# How far off its size a drone let go without flying may be, and off the still case's lengths one let go flying (the
# physics moves it once a frame, auto scale sizes it once a tick, so it's up to a frame's flight off)
SIZE_SLACK, LENGTHS_SLACK = 1e-3, 0.1

# The zoom control on an axis of its own (the orbit switch's), in a copy of the scene
MAKE_SCENE = """
import bpy
axes = bpy.context.scene.control_axes
axes.zoom, axes.orbit = "4", "none"
bpy.ops.wm.save_as_mainfile(filepath={path!r})
"""

# Each tick's zoom, the drone's size and its lengths from the cube's surface, in or out of it
PROBE = """
import importlib

def setup(m):
    controls = importlib.import_module(m.__package__ + ".controls")
    real = controls.convert

    def convert(raw, scene):
        converted = real(raw, scene)
        # (The core's drone after its last step, not the pose drawn, which is up to a step behind)
        at, _turn, _frame, size = m.core_flight.current.drone.pose
        off = [abs(at[k] - (0.0, 60.0, 0.0)[k]) - 5.0 for k in range(3)]
        height = sum(max(x, 0.0) ** 2 for x in off) ** 0.5 or -max(off)
        print("TICK", converted["zoom"], size, height / size)
        return converted

    controls.convert = convert
"""


def fly(work, scene, name):
    """The size a drone let go of its zoom has two ticks on, as a share of its size then, and its lengths from the
    surface"""
    lengths, zoom, held, throttle, _ = CASES[name]
    plan = {"start": {"location": [0.0, 55.0 - lengths, 0.0], "look_at": [0.0, 60.0, 0.0], "scale": 1.0,
                      "click_select": "Target"},
            "settings": {"auto_scale": True, "auto_scale_mesh": True, "auto_scale_max_at_start": False, "loop": False},
            "duration": held + 0.2,
            "sticks": [{"t": 0.0, "click": 0.0, "throttle": 0.0, "zoom": 0.0}, {"t": 0.02, "click": 1.0},
                       {"t": 0.05, "zoom": zoom, "throttle": throttle}, {"t": 0.05 + held, "zoom": zoom},
                       {"t": 0.051 + held, "zoom": 0.0}]}
    path = os.path.join(work, name + ".json")
    with open(path, "w") as f:
        json.dump(plan, f)
    run = subprocess.run([BLENDER, "-b", scene, "--python-exit-code", "1", "--python", FLIGHT_SIM, "--", path, "--out",
                          os.path.join(work, name), "--every", "100000", "--timing", "--addon", "working", "--probe",
                          os.path.join(work, "probe.py")], capture_output=True, text=True)
    ticks = [tuple(map(float, line.split()[1:])) for line in re.findall(r"^TICK .*$", run.stdout, re.M)]
    let_go = [i for i in range(1, len(ticks)) if ticks[i - 1][0] != 1.0 and ticks[i][0] == 1.0]
    if run.returncode or len(let_go) != 1 or let_go[0] + 2 >= len(ticks):
        sys.exit(f"{run.stdout[-2000:]}{run.stderr[-2000:]}\nZOOM RELEASE FAIL: {name} didn't fly")
    before, after = ticks[let_go[0]], ticks[let_go[0] + 2]
    return after[1] / before[1], after[2]


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else SCENE
    failed, lengths = 0, {}
    with tempfile.TemporaryDirectory() as work:
        scene = os.path.join(work, "zoom.blend")
        for name, text in (("scene.py", MAKE_SCENE.format(path=scene)), ("probe.py", PROBE)):
            with open(os.path.join(work, name), "w") as f:
                f.write(text)
        subprocess.run([BLENDER, "-b", source, "--python-exit-code", "1", "--python", os.path.join(work, "scene.py")],
                       check=True, capture_output=True)
        for name, (*_, against) in CASES.items():
            size, lengths[name] = fly(work, scene, name)
            if against is None:
                ok = abs(size - 1.0) <= SIZE_SLACK
                found = f"{size:.4f} of its size, {lengths[name]:.2f} lengths away"
            else:
                ok = abs(lengths[name] / lengths[against] - 1.0) <= LENGTHS_SLACK
                found = f"{lengths[name]:.2f} lengths away, {lengths[against]:.2f} without flying"
            failed += not ok
            print(f"ZOOM RELEASE {name} {'ok' if ok else 'FAILED'}: {found}")
    print(f"ZOOM RELEASE FAIL ({failed})" if failed else "ZOOM RELEASE PASS")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
