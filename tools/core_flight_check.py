"""The drone's flight by the core (core_flight.py), checked: the core repo's recorded features scenarios
(eternal_return_core's tools/record_reference_features.py: scale, zoom, lens clip, loop, orbit, auto scale, tidal lock,
on the features scene's cube) flown through this repo's flight harness (tools/probes/core_flight.py logs them), the rig
Blender draws against the core's pose. Some are flown again with Camera Tilt changed mid-flight (TILTED:
tools/probes/tilt_change.py), some longer with other settings (LONGER: the scale held at its least without a loop), and
some with the world moved off its first coordinates before the flight (MOVED). And flights of their own (MORE): recorded
inputs (each replayed after it: tools/probes/replay_exact.py), a parented drone (tools/probes/parented.py), the ground,
an object that moves over the drone, the Camera control's limits, Scale Camera off, and Wrap and the altitude with
nothing selected.

With --baseline <repo>, each is also flown by another checkout's add-on (the commit before, say), and must match
exactly. The test profile then needs the baseline's add-on (<repo>/tools/install_test.sh <profile>): one from before the
add-on's own flight went flies by the core only with its switch registered. The check stops if a flight wasn't the core's.

With --own <repo>, it's compared frame by frame with the flight the add-on had of its own, which went in OWN_FLIGHT's
next commit: the camera's place (world units, and as a share of its distance from the target), the drone's scale and the
clip planes. <repo> is a checkout from before that (git worktree add <repo> <OWN_FLIGHT>, its wheels fetched). The two
don't match to the bit: that flight's physics stepped a frame at a time (1/60 s), the core's steps 0.01 s at a time.

The maps (MAPS: the core repo's shadow run's dives, tools/core_shadow_all.py's, at a surface map, a sphere, the Earth,
an endless fractal, a Mandelbrot floor and an Earth of 3D tiles) fly the same way, the map's loops and recenters the
add-on's, relabeling the core's drone. Two flights' places don't compare (each loop and recenter relabels the world, the
two a frame apart at times), so they're compared by what a relabel leaves as it was: the drone's height over the map in
drone scales, and its depth (log2 of its true scale); and each flight's worst change of them from one frame to the next,
a jump at a loop showing there. Over a Mandelbrot floor, also how far each flight's drone moves in the set from one
frame to the next (the c under it and the zoom): a floor that didn't follow a loop jumps there.

Run with the system Python, from anywhere:

    python3 tools/core_flight_check.py <work dir> [--baseline <repo>] [--own <repo>] [scenario or map ...]

The features scene (~/blender_tests/features_vectors/features.blend) and each map flown are copied into the work dir
(opened and saved there, their relative paths remapped to the originals); nothing else is written.
"""
import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from fractions import Fraction

# (Another machine's by the environment: a cloud session's bpy module behind a script that takes Blender's arguments)
BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")
# The last commit with the add-on's own flight (--own)
OWN_FLIGHT = "f6fc22c"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORE = os.environ.get("CORE_REPO", os.path.expanduser("~/workspaces/eternal_tide"))
SCENE = os.environ.get("FEATURES_SCENE", os.path.expanduser("~/blender_tests/features_vectors/features.blend"))
TARGET = (0.0, 60.0, 0.0)
# (Or a folder of tools/make_test_maps.py's, where there are none)
TESTS = os.environ.get("TEST_MAPS", os.path.expanduser("~/blender_tests"))
# A dive (the core repo's core_shadow_all.py's): the click held from just after the start, the throttle eased in from
# half a second to 1.5 s
DIVE = lambda throttle: [{"t": 0.0, "throttle": 0.0, "click": 0}, {"t": 0.02, "click": 1}, {"t": 0.5, "throttle": 0.0},
                         {"t": 1.5, "throttle": throttle}]
SPHERE = {"start": {"click_select": "Sphere", "look_at": [0.0, 0.0, 0.0], "track": True}, "duration": 20.0,
          "sticks": DIVE(0.6)}
MANDELBROT = {"relative_to": "Mandelbrot", "scale": 1.0, "clip": [0.5, 50000.0]}
# name: (the map, its flight plan or a plan file's path)
MAPS = {
    "darb_dive": (f"{TESTS}/darb_surface/darb_torus.blend",
                  {"start": {"click_select": "DarbTorus", "look_at": [0.0, -60.0859430858067, 8.782375786985668],
                             "track": True}, "duration": 20.0, "sticks": DIVE(1.0)}),
    "sphere_dive": (f"{TESTS}/sphere/sphere_cube.blend", SPHERE),
    "plane_dive": (f"{TESTS}/plane/endless_plane.blend",
                   {"start": {"click_select": "EndlessPlane", "look_at": [0.0, 0.0, 0.0], "track": True},
                    "duration": 8.0, "sticks": DIVE(0.6)}),
    "earth_dive": (f"{TESTS}/sphere/earth/earth.blend", SPHERE),
    "gems_dive": (f"{TESTS}/gem_galaxy/gem_galaxy.blend", f"{TESTS}/gem_galaxy/flights/gems_dive.json"),
    # A Mandelbrot floor: its config's auto scale to the mesh, loops by 2 about the point below, the floor's mapping
    # following each (the add-on's loops, flown by the core too: core_flight.host_loops())
    "mandelbrot_dive": (f"{TESTS}/mandelbrot/mandelbrot_exact.blend",
                        {"start": dict(MANDELBROT, location=[-6.0, 0.0, 6.0], click_at=[0.0, 0.0, 0.0],
                                       look_at=[0.0, 0.0, 0.0], track=True), "duration": 30.0, "sticks": DIVE(0.5)}),
    "mandelbrot_climb": (f"{TESTS}/mandelbrot/mandelbrot_exact.blend",
                         {"start": dict(MANDELBROT, location=[0.0, 0.0, 9.0], click_at=[10.0, 0.0, 0.0], turn_at=0.3,
                                        look_at=[40.0, 0.0, 30.0]),
                          "settings": {"auto_scale_max_at_start": False}, "duration": 20.0, "sticks": DIVE(0.6)}),
    # An Earth of 3D tiles: headless, no tile streams (no window to draw in), so its floor over their ground (the core's
    # floor hook) never comes into it; measured to the sphere at the valley level it starts with (tiles_base)
    "google_earth_dive": (f"{TESTS}/sphere/earth/google_earth.blend", dict(SPHERE, duration=8.0)),
}
# The same dives recorded (Record), each replayed after it (tools/probes/replay_exact.py): a map's loop moves the drone
# and then updates the scene, which reads a recorded Drone back from its keys. Keyed only at the frame's end, the drone
# was back where it was before each loop: 20,000 units out in 8 s on a sphere map. (The add-on's own flight keyed it at
# the end of a tick: its recordings of a dive have the camera tens of drone scales off for a frame at the loops.)
RECORDED = {"darb_record": "darb_dive", "sphere_record": "sphere_dive", "mandelbrot_record": "mandelbrot_dive"}
for _name, _dive in RECORDED.items():
    MAPS[_name] = (MAPS[_dive][0], dict(MAPS[_dive][1], duration=8.0, other_settings={"record": True}))
# The same dives with Wrap turned on once the map is clicked, whose config turns it off (tools/probes/
# settings_change.py), and no Pivot: its ranges are about the map's object, the anchor's point, near the drone. The core
# measured them from the map's center, as far off as the map is deep: a sphere's dive jumped about and got a tenth as
# deep, and over the endless plane, 200 levels deep, the camera was at NaN. The ranges are wide enough for every dive
# (WIDE_WRAP), so about the right pivot nothing wraps and each flight's line is its plain dive's: at the add-on's 10
# units, a drone 23 units off a globe wrapped at every loop, into the globe or past it, and a flight by the add-on and
# one by the core soon had nothing in common.
WRAPPED = {"sphere_wrapped": "sphere_dive", "plane_wrapped": "plane_dive"}
for _name, _dive in WRAPPED.items():
    MAPS[_name] = MAPS[_dive]
# A drone at rest at the most its scale may be, on a carrier that turns over a looping map: its scale comes back from the
# carrier's space a rounding over the most, and flown by the core it looped up and down for that (6 times in 2 s)
RIDDEN = {"plane_ride": "plane_dive"}
for _name, _dive in RIDDEN.items():
    MAPS[_name] = (MAPS[_dive][0], dict(MAPS[_dive][1], duration=2.0, start=dict(MAPS[_dive][1]["start"], scale=1.0),
                                        sticks=[{"t": 0.0, "click": 0}, {"t": 0.02, "click": 1}]))
# Dives let go of (braked), and then orbit or zoom held where there's no center to go about: over an endless plane, and so
# deep on a sphere (some 90 levels) that its center is far past core_flight.PIVOT_REACH. They go about the point straight
# below (core_flight.map_pivot()): about the center, the camera was at NaN on their first frame.
# name: (the dive, how long it dives, the control held, and the stick that turns the drone)
TURNED = {"plane_orbit": ("plane_dive", 4.0, "orbit", "yaw"), "sphere_orbit": ("sphere_dive", 9.0, "orbit", "yaw"),
          "plane_zoom": ("plane_dive", 4.0, "zoom", None)}
for _name, (_dive, _end, _held, _turned) in TURNED.items():
    _rest = {_key: 0.0 for _key in (_held, _turned) if _key}
    MAPS[_name] = (MAPS[_dive][0], dict(MAPS[_dive][1], duration=_end + 4.0, settings={"auto_brake": True}, sticks=[
        dict(MAPS[_dive][1]["sticks"][0], **_rest), *MAPS[_dive][1]["sticks"][1:], {"t": _end, "throttle": 0.6},
        {"t": _end + 0.5, "throttle": 0.0}, dict(_rest, t=_end + 2.0),
        dict({_key: 0.5 for _key in _rest}, t=_end + 2.1)]))
# A dive on the torus from 3 units off, tidal lock on with its Mesh off once the map is clicked: it keeps the way to the
# map's center, however far that is (tools/probes/settings_change.py), and doesn't turn the view when the center passes
# out of zoom's and orbit's reach (some 40 levels down, at 8 s), nor when orbit is held from 11 s on and let go again
MAPS["torus_orbit"] = (MAPS["darb_dive"][0], {
    "start": dict(MAPS["darb_dive"][1]["start"], location=[0.0, -62.3, 10.8], scale=1.0), "duration": 13.0,
    "settings": {"auto_brake": True},
    "sticks": [{"t": 0.0, "throttle": 0.0, "click": 0, "orbit": 0.0, "yaw": 0.0}, {"t": 0.02, "click": 1},
               {"t": 0.5, "throttle": 0.0}, {"t": 1.0, "throttle": 1.0}, {"t": 9.0, "throttle": 1.0},
               {"t": 9.5, "throttle": 0.0}, {"t": 11.0, "orbit": 0.0, "yaw": 0.0},
               {"t": 11.2, "orbit": 0.5, "yaw": 0.5}, {"t": 12.3, "orbit": 0.5, "yaw": 0.5},
               {"t": 12.5, "orbit": 0.0, "yaw": 0.0}]})
# Recorded scenarios flown again with Camera Tilt changed from 90 to 60 degrees halfway (tools/probes/tilt_change.py),
# name: (the scenario, its duration, its sticks in place of its own or None, more probes). Orbiting about the drone's
# axes (the camera's), the yaw stick turns the drone about the camera's Z, which the tilt turns: a flight that kept the
# camera's old turn on the drone orbits the old way, and looks it. At rest (no sticks but
# the click, zero gravity: tools/probes/zero_gravity.py), nothing of the drone's pose changes, and the core's write()
# skips such frames: the camera must turn all the same.
CLICK = [{"t": 0.0, "click": 0.0}, {"t": 0.02, "click": 1.0}]
TILTED = {"orbit_yaw_tilted": ("orbit_yaw", 1.0, None, ()),
          "rest_tilted": ("orbit_yaw", 1.5, CLICK, ("zero_gravity",))}

# Recorded scenarios flown again longer with other settings, name: (the scenario, its settings in place of its own, its
# duration). The scale control held down for 20 s, the scene not looping: Blender draws the drone in float32, so it's
# held at the add-on's least scale (scaling_settings.DEFAULT_MIN_SCALE); the core's float64 flight, not held, shrank on
# past it (its float32 matrix a scale of 0 by 25 s: core_flight.scale_limits()).
LONGER = {"scale_down_held": ("scale_loop", {"loop": False}, 20.0)}

# Recorded scenarios flown again with the world moved off its first coordinates before the flight (Keep Drone at
# Origin's move: tools/probes/world_moved.py), name: (the scenario, the probe). It must fly as it does unmoved. With the
# scene not evaluated after the move (world_moved_stale.py), the check is the rig against the core's pose, which was 28
# off after a second of scaling up (the core's flight started from the Drone object's stale matrix_world; the add-on's
# own flight started from the drone's old place in the harness, the move, 6.2, apart throughout).
MOVED = {"scale_up_moved": ("scale_up", "world_moved"), "auto_scale_moved": ("auto_scale_capped", "world_moved"),
         "scale_up_moved_stale": ("scale_up", "world_moved_stale")}


# A click on nothing the harness can select (the drone itself): nothing selected
NOTHING = {"start": {"location": [0.0, 0.0, 3.0], "look_at": [0.0, 60.0, 20.0], "scale": 1.0, "click_select": "Drone"}}
FAR = {"location": [1000.0, 0.0, 0.0], "look_at": [0.0, 60.0, 0.0], "scale": 0.01, "click_select": "Target"}
TURNS = [{"t": 0.0, "throttle": 0.0, "yaw": 0.0, "pitch": 0.0, "roll": 0.0}, {"t": 0.3, "throttle": 0.6},
         {"t": 0.8, "pitch": 0.0}, {"t": 1.0, "pitch": 0.3}, {"t": 1.8, "pitch": -0.2, "yaw": 0.0},
         {"t": 2.4, "yaw": 0.5, "roll": 0.0}, {"t": 3.0, "roll": 0.6}, {"t": 4.0, "throttle": -0.5}]
RECORD = {"other_settings": {"record": True}}
CREEP = {"start": FAR, "sticks": CLICK + [{"t": 0.0, "yaw": 0.0}, {"t": 0.1, "yaw": 0.3}]}
ORIGIN = {"start": {"location": [0.0, 0.0, 0.0], "look_at": [0.0, 60.0, 0.0], "scale": 5e-4, "click_select": "Target"},
          "settings": {"keep_drone_at_origin": True}}
RIDE = lambda carrier, **more: dict({"probes": ("parented",), "env": {"CARRIER": carrier}, "sticks": TURNS,
                                     "duration": 3.0}, **more)
# (Wrap turned on once the flight's click is made, its config having turned it off: tools/probes/settings_change.py)
WRAP = {"SETTINGS": json.dumps({"wrap": True, "wrap_custom_pivot": False})}
TIDAL = {"SETTINGS": json.dumps({"tidal_lock": True, "tidal_lock_mesh": False})}
WIDE_WRAP = {"SETTINGS": json.dumps({"wrap": True, "wrap_custom_pivot": False, "wrap_split_axes": False,
                                     "wrap_range": [-1000.0, 1000.0]})}
PHYSICS = lambda **physics: {"DRONE_PHYSICS": json.dumps(physics)}
# Flights of their own, name: their plan (settings, sticks, duration, other_settings, start: START's unless given), the
# control_axes they map, probes, and what the probes read from the environment
MORE = {
    "record_turns": dict(RECORD, sticks=TURNS, duration=4.0, probes=("replay_exact",)),
    "record_auto_scale": dict(RECORD, settings={"auto_scale": True, "auto_scale_mesh": True,
                                                "auto_scale_max_at_start": False},
                              sticks=CLICK + TURNS[:-2] + [{"t": 0.0, "scale": 0.0}, {"t": 1.8, "scale": 0.0},
                                                           {"t": 2.4, "scale": 0.6}, {"t": 4.0, "throttle": -0.5}],
                              duration=4.0, probes=("replay_exact",)),
    # Looping, orbiting and tidally locked, far enough for a recenter (500 drone units) and for Keep Drone at Origin.
    # The add-on's own flight, recording, forgot a loop's move of the drone in the same frame and looped again in the
    # next, with the clip planes scaled twice: they stayed 4 times too far out, and the timeline had a frame out of
    # place.
    "record_loops": dict(RECORD, settings={"keep_drone_at_origin": True, "tidal_lock": True, "loop": True,
                                           "loop_factor": 4.0, "min_scale": 0.5, "max_scale": 2.0},
                         sticks=CLICK + [{"t": 0.0, "throttle": 0.0, "orbit": 0.0, "yaw": 0.0, "scale": 0.0},
                                         {"t": 0.3, "throttle": -0.9}, {"t": 0.5, "scale": -0.9, "orbit": 0.0},
                                         {"t": 0.6, "yaw": 0.2, "orbit": 1.0}], duration=3.0, probes=("replay_exact",)),
    # Angle mode's leveling and limit, and gravity toward the selected object
    "record_angle": dict(RECORD, settings={"flight_mode": "ANGLE", "keep_drone_at_origin": True},
                         sticks=CLICK + [{"t": 0.0, "throttle": 0.0, "pitch": 0.0, "roll": 0.0},
                                         {"t": 0.3, "throttle": 0.9, "pitch": 0.7}, {"t": 1.5, "pitch": 0.7},
                                         {"t": 1.7, "pitch": -0.4, "roll": 0.8}, {"t": 3.0, "roll": 0.6}],
                         duration=3.0, probes=("replay_exact", "drone_physics"), env=PHYSICS(gravity=-9.81)),
    "parented_moves": RIDE("move"), "parented_grows": RIDE("grow"), "parented_vertex": RIDE("vertex"),
    "parented_bone": RIDE("bone"),
    "parented_still": RIDE("still"), "parented_let_go": RIDE("let_go"),
    # Auto scale by the ride, as by the flight
    "parented_auto_scale": RIDE("move", settings={"auto_scale": True, "auto_scale_max_at_start": False}, sticks=CLICK),
    # The scale's limits, of the drone's own scale in its parent's space, half the world's size (0.25 at the least)
    "parented_limits": RIDE("still", settings={"min_scale": 0.5, "max_scale": 2.0},
                            sticks=CLICK + [{"t": 0.0, "scale": 0.0}, {"t": 0.05, "scale": -1.0}]),
    # Turning on the spot a thousand units out, on a carrier that creeps 0.12 units: each frame's move is some float
    # roundings there, taken for none, and the core's drone was left behind by all of it (its place is then 0.12 apart)
    "parented_slow": RIDE("slow", **CREEP), "parented_slow_bone": RIDE("slow_bone", **CREEP),
    # Parented anew to the same bone or vertex in flight, where it is: no ride (flown by the core it jumped 4 and 8 units)
    "parented_bone_again": RIDE("bone_again"), "parented_vertex_again": RIDE("vertex_again"),
    # Keep Drone at Origin moves the world, the carrier with it, a few times under the drone: no ride
    "parented_origin": RIDE("move", **ORIGIN), "parented_origin_bone": RIDE("bone", **ORIGIN),
    # At the most its scale may be, twice the world's in its parent's space: a rounding over it, the core looped at once
    "parented_at_limit": RIDE("still", settings={"loop": True, "loop_factor": 4.0, "min_scale": 0.25, "max_scale": 2.0},
                              sticks=CLICK),
    "parented_record": RIDE("grow", probes=("parented", "replay_exact"), **RECORD),
    # The world's floor (Ground Height), flown into. The add-on's own flight compared it with the Drone object's own
    # Z, world Y on the drone Add Drone builds: it went through.
    "ground": {"start": {"location": [0.0, 0.0, 3.0], "look_at": [0.0, 1.0, -12.0], "scale": 1.0}, "duration": 3.0,
               "sticks": [{"t": 0.0, "throttle": 0.0}, {"t": 0.3, "throttle": 0.5}], "probes": ("drone_physics",),
               "env": PHYSICS(ground=True, ground_height=1.0)},
    # Stop at surface on a mesh that does the moving
    "target_moves": {"settings": {"auto_scale": True, "auto_scale_mesh": True, "auto_scale_max_at_start": False},
                     "sticks": CLICK + [{"t": 0.0, "throttle": 0.0}, {"t": 0.3, "throttle": 0.5}], "duration": 1.4,
                     "probes": ("target_moves",)},
    "camera_limits": {"settings": {"min_scale": 0.1, "max_scale": 2.0}, "duration": 10.0,
                      "sticks": [{"t": 0.0, "camera": 0.0}, {"t": 0.05, "camera": -1.0}, {"t": 4.5, "camera": -1.0},
                                 {"t": 4.6, "camera": 1.0}], "axes": {"camera": "7", "lens_clip": "none"}},
    "scale_camera_off": {"settings": {"scale_camera": False}, "duration": 1.0,
                         "sticks": CLICK + [{"t": 0.0, "scale": 0.0}, {"t": 0.05, "scale": 0.8}]},
    # Wrap with nothing selected, the world moved: about the world's first origin, so every place of a flight (they're
    # in its coordinates) is within 10 of it, but for a frame's flight. (Against another flight, a wrap a frame apart
    # puts the two a range apart there.)
    "wrap_nothing": dict(NOTHING, sticks=CLICK + [{"t": 0.1, "throttle": 0.0}, {"t": 0.2, "throttle": 1.0}],
                         duration=4.0, probes=("world_moved", "settings_change"), env=WRAP),
    "altitude_moved": dict(NOTHING, sticks=CLICK + [{"t": 0.1, "throttle": 0.0}, {"t": 0.2, "throttle": 0.5}],
                           duration=2.0, probes=("world_moved",)),
}


def scenarios():
    """The core repo's recorded scenarios and their starts (record_reference_features.py, read, not run)"""
    path = os.path.join(CORE, "tools", "record_reference_features.py")
    spec = importlib.util.spec_from_file_location("record_reference_features", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SCENARIOS, module.START, module.STARTS


def fly(repo, scene, plan, out, core, probes=(), more_env=None):
    """One flight through repo's harness and add-on, by the core (core: a checkout from before the add-on's own flight
    went has a switch for it) or by the add-on, with more probes (tools/probes/) after the core_flight one, and what
    they read from the environment; the probe's log, or None (with the output's tail printed)"""
    # (a key that isn't one: headless, no tile streams, but an Earth of 3D tiles never asks Google with the real one)
    env = dict(os.environ, CORE_FLIGHT="1" if core else "0", GOOGLE_MAPS_API_KEY="no-key-in-tests",
               **(more_env or {}))
    probe_args = []
    for name in ("core_flight",) + tuple(probes):
        probe_args += ["--probe", os.path.join(REPO, "tools", "probes", name + ".py")]
    run = subprocess.run([BLENDER, "-b", scene, "--python", os.path.join(repo, "tools", "flight_sim.py"), "--", plan,
                          "--out", out, "--every", "100000", "--timing", "--addon", "working"] + probe_args,
                         env=env, capture_output=True, text=True)
    path = os.path.join(out, "core_flight.json")
    if run.returncode != 0 or not os.path.exists(path) or "Traceback" in run.stdout + run.stderr:
        print((run.stdout + run.stderr)[-3000:])
        return None
    with open(path) as f:
        log = json.load(f)
    if core and log["mode"] != "core":
        # (a working copy uses the installed add-on's registered settings, its switch among them: flight_sim.py)
        sys.exit(f"{repo} wasn't flown by the core: the test profile needs that checkout's own add-on "
                 f"({os.path.join(repo, 'tools', 'install_test.sh')} <profile>)")
    log["events"] = [line[6:] for line in run.stdout.splitlines() if line.startswith("EVENT")]
    log["tilt"] = next((line[5:] for line in run.stdout.splitlines() if line.startswith("TILT")), None)
    log["replay"] = "; ".join(line for line in run.stdout.splitlines() if line.startswith(("REPLAY", "TIMELINE")))
    timing = [line.split() for line in run.stdout.splitlines() if line.startswith("TIMING")]
    # The main thread's ms a frame: its ticks' (the add-on's features), and its frame step's (the add-on's physics, or
    # the core's frame), medians
    log["tick_ms"] = (f"{timing[0][timing[0].index('ms/frame') + 2]}+{timing[0][timing[0].index('step') + 2]}"
                      if timing else "?")
    return log


def loops(log):
    """The frames a loop jumped the drone's scale at (by more than 1.5 times either way)"""
    frames = log["frames"]
    return [y["frame"] for x, y in zip(frames, frames[1:]) if not 1 / 1.5 < y["scale"] / x["scale"] < 1.5]


def compare(a, b, step=False):
    """How far two logs' flights part, frame by frame: (worst place in world units, worst place as a share of the
    distance to the target, worst scale ratio - 1, worst clip ratio - 1, frames compared; other(): the rest). With
    step, b's core's last step in place of the pose it showed. Not on the frames between a loop of one and the same
    loop of the other (a frame apart: the steps' timing), where the two are a loop's factor apart."""
    worst = [0.0, 0.0, 0.0, 0.0]
    apart = set()
    for p, q in zip(loops(a), loops(b)):
        apart |= set(range(min(p, q), max(p, q)))
    frames = [(x, y) for x, y in zip(a["frames"], b["frames"]) if x["frame"] not in apart]
    for x, y in frames:
        if step:
            y = y["core_step"]
        place = math.dist(x["location"], y["location"])
        away = max(math.dist(x["location"], TARGET), 1e-9)
        scale = abs(x["scale"] / y["scale"] - 1.0)
        clip = max(abs(p / q - 1.0) for p, q in zip(x["clip"], y["clip"]))
        worst = [max(w, v) for w, v in zip(worst, (place, place / away, scale, clip))]
    return (*worst, len(frames))


def other(a, b):
    """What compare() leaves out of two logs' flights: the worst ratio - 1 of the camera's own scale, and the readouts
    each ended with"""
    camera = max(abs(x["camera_scale"] / y["camera_scale"] - 1.0) for x, y in zip(a["frames"], b["frames"]))
    ends = " / ".join(", ".join(log["frames"][-1]["readouts"].values()) for log in (a, b))
    return f"camera's own scale {camera:.2%}; readouts at the end {ends}"


def span(log):
    """The least and most of a flight's places along each axis (world units)"""
    axes = zip(*(frame["location"] for frame in log["frames"][20:]))
    return ", ".join(f"{min(axis):.1f} to {max(axis):.1f}" for axis in axes)


def summary(name, core):
    """A flight by the core on its own: where it ended, whether the rig Blender draws shows the core's pose, its loops,
    its main thread's time, and what the other probes said of it (a recording's replay)"""
    end = core["frames"][-1]
    line = (f"CHECK {name}: {len(core['frames'])} frames, end scale {end['scale']:.4g}, selected "
            f"{end['selected'] or '-'}; rig against the core's pose: place {core['worst_place']:.1e}, turn "
            f"{core['worst_turn']:.1e}; loops at frames {loops(core)}; ms a frame, ticks + frame step, median "
            f"{core['tick_ms']}")
    if core["tilt"] is not None:
        line += f"; tilt {core['tilt']}"
    if core["replay"]:
        line += f"; replayed: {core['replay']}"
    return line


def against_baseline(core, before):
    """Whether another checkout's flight by the core is this one's, exactly"""
    if before is None:
        return "; against the baseline: ITS FLIGHT FAILED"
    return f"; against the baseline: {'the same' if before['frames'] == core['frames'] else 'DIFFERENT'}"


def map_compare(a, b):
    """How far two logs' flights on a map part, frame by frame (MAPS): (worst height ratio - 1, worst depth apart, frames
    compared), and each flight's worst change from one frame to the next of its height (as a ratio - 1) and depth"""
    frames = [(x, y) for x, y in zip(a["frames"], b["frames"]) if "height" in x and "height" in y and x["height"] > 0.0]
    height = max((abs(y["height"] / x["height"] - 1.0) for x, y in frames), default=0.0)
    depth = max((abs(y["depth"] - x["depth"]) for x, y in frames), default=0.0)

    def jumps(log):
        on = [f for f in log["frames"] if "height" in f and f["height"] > 0.0]
        return (max((abs(y["height"] / x["height"] - 1.0) for x, y in zip(on, on[1:])), default=0.0),
                max((abs(y["depth"] - x["depth"]) for x, y in zip(on, on[1:])), default=0.0))
    return height, depth, len(frames), jumps(a), jumps(b)


def view_jerk(log):
    """A log's worst change of how much its view turns from one frame to the next (degrees): a jump of the view, where a
    steady turn, however fast, is 0"""
    views = [f["view"] for f in log["frames"]]
    turns = [2.0 * math.degrees(math.acos(min(1.0, abs(sum(x * y for x, y in zip(p, q))))))
             for p, q in zip(views, views[1:])]
    return max((abs(y - x) for x, y in zip(turns, turns[1:])), default=0.0)


def mandelbrot_compare(a, b):
    """Over a Mandelbrot floor, where each log's drone is in the set from one frame to the next: (the worst move of the
    c under the camera, in drone scales, and the worst change of the zoom, log2), for a then b, or None without a
    floor. A floor that didn't follow a loop jumps there: the zoom by the loop's factor, the c under the drone too. (Not
    one flight's c against the other's: tracking aims at a world point, which each loop, about a point below a frame
    apart in the two, maps to a slightly different c, so the two drift apart in the set.) The c's are exact (fixed
    point, "re im bits"): deep down, a drone scale is far finer than a float64 c can tell."""
    def c(entry):
        re, im, bits = entry["c"].split()
        return Fraction(int(re, 16), 2 ** int(bits)), Fraction(int(im, 16), 2 ** int(bits))

    def jumps(log):
        frames = [f for f in log["frames"] if "c" in f]
        moved = zoomed = 0.0
        for x, y in zip(frames, frames[1:]):
            (re_x, im_x), (re_y, im_y) = c(x), c(y)
            # (in drone scales: the set's units over its units a drone scale, 2^zoom, the power of 2 exact)
            per_scale = Fraction(2) ** round(x["zoom"])
            across = math.hypot(float((re_y - re_x) / per_scale), float((im_y - im_x) / per_scale))
            moved = max(moved, across * 2.0 ** (round(x["zoom"]) - x["zoom"]))
            zoomed = max(zoomed, abs(y["zoom"] - x["zoom"]))
        return (moved, zoomed) if frames else None
    first, second = jumps(a), jumps(b)
    return None if first is None or second is None else (*first, *second)


def fly_map(name, path, plan, work, baseline, own):
    """A map's dive (MAPS), in a copy of the map: checked (summary()), against another checkout's flight by the core,
    and against the add-on's own (map_compare())"""
    scene = os.path.join(work, name + ".blend")
    # (Zoom, which a map's drone leaves unmapped, takes the lens clip's axis there)
    zoomed = ("c = bpy.context.scene.control_axes\nc.zoom, c.lens_clip = c.lens_clip, 'none'\n"
              if "zoom" in TURNED.get(name, ()) else "")
    subprocess.run([BLENDER, "-b", path, "--python-expr",
                    f"import bpy\n{zoomed}bpy.ops.wm.save_as_mainfile(filepath={scene!r}, copy=True)\n"],
                   check=True, capture_output=True)
    if isinstance(plan, str):
        with open(plan) as f:
            plan = json.load(f)
    plan_path = os.path.join(work, name + ".json")
    with open(plan_path, "w") as f:
        json.dump(plan, f)
    settings = WIDE_WRAP if name in WRAPPED else TIDAL if name == "torus_orbit" else None
    probes = ("replay_exact",) if name in RECORDED else ("settings_change",) if settings else ()
    env = settings
    if name in RIDDEN:
        probes, env = ("parented",), {"CARRIER": "turn"}
    core = fly(REPO, scene, plan_path, os.path.join(work, name + "_core"), True, probes, env)
    if core is None:
        print(f"CHECK {name}: the flight failed")
        return None
    end = core["frames"][-1]
    _, _, _, _, (jump, step) = map_compare(core, core)
    line = (f"{summary(name, core)}; end height {end.get('height', 0):.4g} drone scales, depth "
            f"{end.get('depth', 0):.4g}; worst frame to frame: height {jump:.2%}, depth {step:.3g}, the view's turn "
            f"{view_jerk(core):.2g} degrees")
    if baseline:
        line += against_baseline(core, fly(os.path.abspath(baseline), scene, plan_path,
                                           os.path.join(work, name + "_baseline"), True, probes, env))
    results = {"core": core}
    addon = (fly(os.path.abspath(own), scene, plan_path, os.path.join(work, name + "_addon"), False, probes, env)
             if own else None)
    if addon is not None:
        results["addon"] = addon
        height, depth, frames, (jump_a, step_a), _ = map_compare(addon, core)
        end_a = addon["frames"][-1]
        line += (f"; against the add-on's own flight ({addon['mode']}), {frames} frames on the map: height "
                 f"{height:.2%}, depth {depth:.3g} (log2), its end height {end_a.get('height', 0):.4g}, depth "
                 f"{end_a.get('depth', 0):.4g}; its worst frame to frame: height {jump_a:.2%}, depth "
                 f"{step_a:.3g}, the view's turn {view_jerk(addon):.2g} degrees; its loops {len(loops(addon))}, ms a frame {addon['tick_ms']}")
        in_set = mandelbrot_compare(addon, core)
        if in_set is not None:
            line += (f"; in the Mandelbrot set, worst frame to frame, add-on/core: c below moved {in_set[0]:.3g}/"
                     f"{in_set[2]:.3g} drone scales, zoom {in_set[1]:.3g}/{in_set[3]:.3g} (log2); end zoom "
                     f"{end_a.get('zoom', 0):.4g}/{end.get('zoom', 0):.4g}")
        if addon["replay"]:
            line += f"; its replay: {addon['replay']}"
    print(line, flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work")
    parser.add_argument("--baseline", help="another checkout, whose flights by the core these must match exactly")
    parser.add_argument("--own", help=f"a checkout of {OWN_FLIGHT} or before, whose add-on's own flight to compare with")
    parser.add_argument("only", nargs="*")
    args = parser.parse_args()
    work = os.path.abspath(args.work)
    os.makedirs(work, exist_ok=True)
    base = os.path.join(work, "features.blend")
    shutil.copyfile(SCENE, base)
    all_scenarios, start, starts = scenarios()
    results = {}
    for name, (path, plan) in MAPS.items():
        if name in args.only:
            results[name] = fly_map(name, path, plan, work, args.baseline, args.own)
    runs = [(name, scenario, ()) for name, scenario in all_scenarios.items()]
    runs += [(name, all_scenarios[base][:2] + (sticks or all_scenarios[base][2], duration) + all_scenarios[base][4:],
              tuple(probes) + ("tilt_change",))
             for name, (base, duration, sticks, probes) in TILTED.items()]
    runs += [(name, all_scenarios[base][:1] + (settings, all_scenarios[base][2], duration) + all_scenarios[base][4:], ())
             for name, (base, settings, duration) in LONGER.items()]
    runs += [(name, all_scenarios[base], (probe,)) for name, (base, probe) in MOVED.items()]
    runs += [(name, (None, plan.get("settings", {}), plan["sticks"], plan["duration"], plan.get("axes", {})),
              plan.get("probes", ())) for name, plan in MORE.items()]
    for name, (_description, settings, sticks, duration, axes), probes in runs:
        more = MORE.get(name, {})
        if args.only and name not in args.only:
            continue
        scene = base
        if axes:
            # A control the scene leaves unmapped (zoom) takes another's axis, in a copy of its own
            scene = os.path.join(work, name + ".blend")
            expr = ("import bpy\n" + "".join(f"bpy.context.scene.control_axes.{k} = {v!r}\n" for k, v in axes.items())
                    + f"bpy.ops.wm.save_as_mainfile(filepath={scene!r})\n")
            subprocess.run([BLENDER, "-b", base, "--python-expr", expr], check=True, capture_output=True)
        plan = os.path.join(work, name + ".json")
        with open(plan, "w") as f:
            json.dump({"start": more.get("start", starts.get(name, start)), "settings": settings, "duration": duration,
                       "other_settings": more.get("other_settings", {}), "sticks": sticks}, f)
        env = more.get("env")
        core = fly(REPO, scene, plan, os.path.join(work, name + "_core"), True, probes, env)
        if core is None:
            print(f"CHECK {name}: the flight failed")
            continue
        line, results[name] = summary(name, core), {"core": core}
        if env is WRAP:
            line += f"; places {span(core)}"
        if args.baseline:
            line += against_baseline(core, fly(os.path.abspath(args.baseline), scene, plan,
                                               os.path.join(work, name + "_baseline"), True, probes, env))
        addon = (fly(os.path.abspath(args.own), scene, plan, os.path.join(work, name + "_addon"), False, probes, env)
                 if args.own else None)
        if addon is not None:
            results[name]["addon"] = addon
            place, share, scale, clip, frames = compare(addon, core)
            step_place, step_share, step_scale, step_clip, _frames = compare(addon, core, step=True)
            end = addon["frames"][-1]
            line += (f"; against the add-on's own flight ({addon['mode']}), {frames} frames: place {place:.3g} "
                     f"({share:.2%} of the distance to the target), scale {scale:.2%}, clip {clip:.2%}; its end scale "
                     f"{end['scale']:.4g}, selected {end['selected'] or '-'}, loops at frames {loops(addon)}, ms a "
                     f"frame {addon['tick_ms']}; the core's last step against it: place {step_place:.3g} "
                     f"({step_share:.2%}), scale {step_scale:.2%}, clip {step_clip:.2%}")
            if addon["tilt"] is not None:
                line += f"; its tilt {addon['tilt']}"
            if name in MORE:
                line += "; " + other(addon, core)
            if env is WRAP:
                line += f"; its places {span(addon)}"
            if addon["replay"]:
                line += f"; its replay: {addon['replay']}"
        print(line, flush=True)
    with open(os.path.join(work, "results.json"), "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
