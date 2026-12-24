"""Flight harness probe (tools/flight_sim.py --probe) for Fly by the Core (core_flight.py): the drone as each frame
shows it, logged to <out>/core_flight.json for tools/core_flight_check.py to compare the core's flight with the
add-on's, and, flown by the core, whether the rig Blender draws shows the core's pose.

With CORE_FLIGHT=1 in the environment it turns Fly by the Core on first (registering the switch on the installed
add-on's settings group if that one predates it: the harness flies the working copy with the installed add-on's
registered settings). If the installed core has no flight for Blender yet, it flies by the core repo's own build
(CORE_NATIVE, default ~/workspaces/eternal_tide/python/eternal_return_core/_native.abi3.so), loaded as a
module of its own beside the installed wheel.

Each frame (after the frame's evaluation): the camera's place in the scene's first coordinates (Keep Drone at Origin
undone), the drone's scale, the clip planes, the selection, the readouts (and on a map, its height over it in drone
scales and its depth; over a Mandelbrot floor, also the exact c under the camera and the zoom); flown by the core, also
how far the drawn camera (the depsgraph's, from the Drone object and its triangle) is from the core's camera matrix:
its place (in drone scales) and turn (radians). Prints a COREFLIGHT summary line.
"""
import importlib
import importlib.machinery
import importlib.util
import json
import math
import os
import sys
import types

import bpy
from mathutils import Vector

CORE_NATIVE = os.environ.get("CORE_NATIVE", os.path.expanduser(
    "~/workspaces/eternal_tide/python/eternal_return_core/_native.abi3.so"))
LOG = {"frames": [], "mode": None, "worst_place": 0.0, "worst_turn": 0.0, "reports": []}
STATE = {}


def dev_native():
    """The core repo's binding, as er_core_dev._native (its init is PyInit__native, so it keeps that last name)"""
    sys.modules.setdefault("er_core_dev", types.ModuleType("er_core_dev"))
    loader = importlib.machinery.ExtensionFileLoader("er_core_dev._native", CORE_NATIVE)
    spec = importlib.util.spec_from_file_location("er_core_dev._native", CORE_NATIVE, loader=loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def setup(m):
    try:
        core_flight = importlib.import_module(m.__package__ + ".core_flight")
    except ImportError:
        # An add-on from before Fly by the Core (a baseline): only logged
        STATE["core_flight"] = None
        return
    STATE["core_flight"] = core_flight
    if core_flight.native() is None:
        core_flight.NATIVE = dev_native()
    if os.environ.get("CORE_FLIGHT") == "1":
        options = bpy.context.scene.flight_options
        if not hasattr(options, "core_flight"):
            type(options).core_flight = bpy.props.BoolProperty(name="Fly by the Core", default=False)
        options.core_flight = True


def frame(t, frame_count, m, scene):
    camera = m.drone_camera
    matrix = camera.matrix_world
    entry = {
        "t": round(t, 6), "frame": frame_count,
        "location": list(matrix.translation + Vector(scene.drone_rig.world_offset)),
        "scale": m.drone_obj.matrix_world.to_scale().z, "clip": [camera.data.clip_start, camera.data.clip_end],
        "camera_scale": camera.scale.z, "view": list(matrix.to_3x3().normalized().to_quaternion()),
        "selected": m.selected_obj.name if m.selected_obj_bool and hasattr(m.selected_obj, "name") else "",
        "readouts": dict(m.hud.lines),
    }
    # On a map whose world loops (relabeled by its loops and recenters, so places don't compare): the drone's height
    # over the selected map in drone scales, and its depth (log2 of its true scale: the loops' relabels, odometer.py,
    # and its scale), both the same through a loop or recenter that doesn't jump the view
    selected = m.selected_obj if m.selected_obj_bool else None
    anchored = m.anchored_map(selected) if selected is not None else None
    height = None
    if anchored is not None:
        height = Vector(anchored.surface_vector(selected, matrix.translation)).length
    elif isinstance(selected, bpy.types.Object) and m.fractal.is_fractal(selected):
        height = (m.fractal.closest_point(selected, matrix.translation) - matrix.translation).length
    # Over a Mandelbrot floor (its world loops with the drone whatever is selected): the height over its plane, and
    # where the drone is in the set: the exact c straight below the camera ("re im bits", hex) and the zoom, log2 of
    # the set's units a drone scale, both the same through a loop (the floor's mapping scaled with the drone about
    # the point below: mandelbrot.loop())
    floor = m.mandelbrot.floor_object(scene)
    if floor is not None and selected is not None:
        height = abs(matrix.translation.z - floor.matrix_world.translation.z)
        mapping = m.mandelbrot.mapping_of(floor)
        offset = m.mandelbrot.world_offset(scene)
        re, im, bits = mapping.c_at((matrix.translation.x + offset[0], matrix.translation.y + offset[1]))
        entry["c"] = f"{re:#x} {im:#x} {bits}"
        entry["zoom"] = mapping.log2_units() + math.log2(entry["scale"])
    if height is not None:
        entry["height"] = height / entry["scale"]
        entry["depth"] = float(scene.get(m.odometer.UNIT_KEY, 0.0)) + math.log2(entry["scale"])
    flown = STATE["core_flight"].current if STATE["core_flight"] is not None else None
    LOG["mode"] = "core" if flown is not None else "addon"
    if flown is not None:
        # (A parented drone, evaluated with its parent's move since the core flew: carried along, as the next tick does)
        flown.ride(m.drone_obj)
        # The drawn camera against the core's: the depsgraph's evaluation of what write() put on the rig
        core = flown.camera_matrix
        scale = max(core.to_scale())
        # (a drone shrunk past float32's range: the core's camera matrix, a Matrix, has no size left to measure by)
        place = (matrix.translation - core.translation).length / scale if scale > 0.0 else math.inf
        turn = matrix.to_3x3().normalized().to_quaternion().rotation_difference(
            core.to_3x3().normalized().to_quaternion()).angle
        turn = min(turn, 2.0 * math.pi - turn)
        entry["rig_place"], entry["rig_turn"] = place, turn
        # The core's last step, as against the pose shown (between its last two steps: up to a step behind)
        position, _turn, _frame, scale = flown.drone.pose
        entry["core_scale"] = scale
        entry["core_step"] = {"location": [p + o for p, o in zip(position, scene.drone_rig.world_offset)],
                              "scale": scale, "clip": list(flown.drone.clip)}
        LOG["worst_place"] = max(LOG["worst_place"], place)
        LOG["worst_turn"] = max(LOG["worst_turn"], turn)
    LOG["frames"].append(entry)


def report(out):
    with open(os.path.join(out, "core_flight.json"), "w") as f:
        json.dump(LOG, f)
    last = LOG["frames"][-1] if LOG["frames"] else {}
    print(f"COREFLIGHT mode {LOG['mode']}, {len(LOG['frames'])} frames; rig against the core's pose: worst place "
          f"{LOG['worst_place']:.2e} drone scales, turn {LOG['worst_turn']:.2e} rad; end at {last.get('location')} "
          f"scale {last.get('scale')}")
