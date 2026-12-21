"""Checks what a flight selects and how auto scale follows it, flown through the real add-on code (tools/flight_sim.py)
on a scene built for it: two 2 m cubes from the template (eternal_return.blend), Upper at the origin and Lower 20 m
under it, whose scaling config turns auto scale off. The drone starts 3 m under Upper, Upper clicked, and flies
straight down past Lower with auto scale on, to the nearest surface (Mesh).

    python3 tools/selection_check.py <profile dir> [<out dir>] [--from-scratch]

<profile dir>: a test Blender profile the working add-on is installed in (tools/install_test.sh <profile dir>), never
the user's own. --from-scratch: the scene from Blender's own startup scene (its objects removed) and the add-on's Add
Drone to Scene, not the template (which is the user's: CI has none). BLENDER (environment): Blender's binary, if not
the Mac's. Each flight must show:
  - nearest off: Upper stays selected, and the drone grows past 100x (auto scale, flying away from it)
  - nearest on (Select Nearest): Lower takes over on the way down, a tenth nearer than Upper, and its config holds the
    scale from then on
  - Max Distance 5 (nearest off): flying away from Upper, the drone grows only until Upper is 5 m away measured where
    it was clicked (from 2 m: 2.5x), and holds there
  - Max Distance From the Start (the default): flying away from Upper, selected from the start, the drone stays at its
    starting size (1x)
Prints each flight's selections and scales, then CHECK passed or CHECK FAILED with why; exits 1 on a failure.
"""
import csv
import glob
import json
import os
import subprocess
import sys
import tempfile

BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")
HERE = os.path.dirname(os.path.abspath(__file__))
# The user's template map in their cloud-synced Blender folder, found by pattern so the account name isn't written here
TEMPLATE = next(iter(sorted(glob.glob(os.path.expanduser(
    "~/Library/CloudStorage/ProtonDrive-*-folder/blender/eternal_return.blend")))), "eternal_return.blend")
MAKE = """
import bpy, sys
if "--from-scratch" in sys.argv:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    bpy.ops.er.add_to_scene()
for name, z in (("Upper", 0.0), ("Lower", -20.0)):
    bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 0, z))
    bpy.context.object.name = name
text = bpy.data.texts.new("lower_config")
text.write('{"auto_scale": false}')
bpy.data.objects["Lower"]["scaling_config"] = text
# Upper selected from the start (the flight's first measured distance is Max Distance From the Start's)
for obj in bpy.context.selected_objects:
    obj.select_set(False)
bpy.data.objects["Upper"].select_set(True)
bpy.context.view_layer.objects.active = bpy.data.objects["Upper"]
scene = bpy.context.scene
scene.control_settings.keep_drone_at_origin = False
scene.drone_physics.gravity = 0.0
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1])
"""
# Each flight: its settings over the scene's (control_settings)
FLIGHTS = {
    "nearest_off": {"select_nearest": False, "auto_scale_max_at_start": False},
    "nearest_on": {"select_nearest": True, "auto_scale_max_at_start": False},
    "max_distance": {"select_nearest": False, "auto_scale_max_distance": 5.0, "auto_scale_max_at_start": False},
    "from_start": {"select_nearest": False, "auto_scale_max_at_start": True},
}


def fly(scene, profile, out, name, settings):
    plan = {"start": {"location": [0, 0, -3.0], "look_at": [0, 0.01, -30.0], "click_select": "Upper"},
            "settings": dict({"auto_scale": True, "auto_scale_mesh": True, "auto_deselect": False, "wrap": False,
                              "loop": False}, **settings),
            "duration": 4.0,
            "sticks": [{"t": 0.0, "throttle": 0.0}, {"t": 0.3, "click": 1}, {"t": 0.4, "click": 0},
                       {"t": 0.5, "throttle": 0.3}]}
    path = os.path.join(out, name + ".json")
    with open(path, "w") as f:
        json.dump(plan, f)
    run = subprocess.run([BLENDER, "-b", scene, "--python", os.path.join(HERE, "flight_sim.py"), "--", path,
                          "--out", os.path.join(out, name), "--every", "6"],
                         env=dict(os.environ, BLENDER_USER_RESOURCES=profile), capture_output=True, text=True)
    if "Traceback" in run.stdout + run.stderr:
        print(run.stdout[-3000:] + run.stderr[-3000:])
        raise SystemExit("CHECK FAILED: the flight raised")
    with open(os.path.join(out, name, "log.csv")) as f:
        rows = [(float(r["time"]), float(r["scale"]), r["selected"]) for r in csv.DictReader(f)]
    print(f"{name}: " + " | ".join(f"t{t:.1f} {s:.3g}x {sel}" for t, s, sel in rows[::5]))
    return rows


def main():
    args = [a for a in sys.argv[1:] if a != "--from-scratch"]
    scratch = "--from-scratch" in sys.argv
    profile = os.path.abspath(args[0])
    out = os.path.abspath(args[1]) if len(args) > 1 else tempfile.mkdtemp(prefix="selection_check_")
    os.makedirs(out, exist_ok=True)
    scene = os.path.join(out, "selection.blend")
    make = os.path.join(out, "make.py")
    with open(make, "w") as f:
        f.write(MAKE)
    # With the add-on loaded (its scene settings)
    made = subprocess.run([BLENDER, "-b"] + ([] if scratch else [TEMPLATE]) + ["--python", make, "--", scene]
                          + (["--from-scratch"] if scratch else []),
                          env=dict(os.environ, BLENDER_USER_RESOURCES=profile), capture_output=True, text=True)
    if not os.path.exists(scene):
        print(made.stdout[-3000:] + made.stderr[-3000:])
        raise SystemExit("CHECK FAILED: the scene wasn't built")
    rows = {name: fly(scene, profile, out, name, settings) for name, settings in FLIGHTS.items()}
    failures = []
    after_click = [r for r in rows["nearest_off"] if r[0] > 0.5]
    if {sel for _, _, sel in after_click} != {"Upper"}:
        failures.append("nearest off: the selection changed from Upper")
    if after_click[-1][1] < 100.0:
        failures.append(f"nearest off: auto scale grew the drone only to {after_click[-1][1]:.3g}x")
    switched = [r for r in rows["nearest_on"] if r[2] == "Lower" and r[0] > 0.5]
    if not switched:
        failures.append("nearest on: Lower never took over")
    elif abs(rows["nearest_on"][-1][1] - switched[0][1]) > 1e-3 * switched[0][1]:
        failures.append(f"nearest on: the scale went on from {switched[0][1]:.4g}x to {rows['nearest_on'][-1][1]:.4g}x "
                        "after Lower's config turned auto scale off")
    held = max(s for _, s, _ in rows["max_distance"])
    if abs(held - 2.5) > 0.01 * 2.5:
        failures.append(f"Max Distance: the drone grew to {held:.4g}x, not 2.5x (5 m of 2)")
    biggest = max(s for _, s, _ in rows["from_start"])
    if abs(biggest - 1.0) > 0.01:
        failures.append(f"From the Start: the drone grew to {biggest:.4g}x flying away, not its starting 1x")
    print("\n".join(f"CHECK FAILED: {f}" for f in failures) or f"CHECK passed (flights in {out})")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
