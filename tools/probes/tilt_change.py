"""Flight harness probe (tools/flight_sim.py --probe): Camera Tilt changed mid-flight, as the panel changes it (the
property set: its update tags the scene, and the camera's tilt driver, rig.drive_camera_tilt(), turns the camera at
the next frame's evaluation), which the core's flight must follow (core_flight.CoreDrone.flight()). Given after
tools/probes/core_flight.py, whose log then shows a frame's rig against the core's pose before the change. TILT_AT
(seconds, default 0.5) and TILT_TO (degrees, default 60) from the environment.

Each frame from the change on, it also measures how far the camera the add-on's features read (flight.
get_camera_matrix(): the core's camera) looks from the camera Blender draws (radians), and prints a TILT summary line: a
flight that didn't follow the change keeps looking the old way, the change's angle off.
"""
import math
import os

import bpy

TILT_AT = float(os.environ.get("TILT_AT", "0.5"))
TILT_TO = math.radians(float(os.environ.get("TILT_TO", "60")))
STATE = {"changed": None, "worst": 0.0, "frames": 0}


def frame(t, frame_count, m, scene):
    if STATE["changed"] is not None:
        # The camera the features read against the one drawn, from the first frame evaluated after the change
        drawn = m.drone_camera.matrix_world.to_3x3().normalized().to_quaternion()
        read = m.get_camera_matrix().to_3x3().normalized().to_quaternion()
        turn = drawn.rotation_difference(read).angle
        STATE["worst"] = max(STATE["worst"], min(turn, 2.0 * math.pi - turn))
        STATE["frames"] += 1
    elif t >= TILT_AT:
        before = scene.drone_physics.camera_tilt
        scene.drone_physics.camera_tilt = TILT_TO
        # Evaluated at once, as a windowed Blender redraws the view after a panel change, before the flight's next tick
        bpy.context.view_layer.update()
        STATE["changed"] = (t, frame_count, before)


def report(out):
    if STATE["changed"] is None:
        print(f"TILT never changed (the flight ended before {TILT_AT:g} s)")
        return
    t, frame_count, before = STATE["changed"]
    print(f"TILT Camera Tilt {math.degrees(before):g} -> {math.degrees(TILT_TO):g} degrees at {t:.3f} s (frame "
          f"{frame_count}); the features' camera against the drawn one over the {STATE['frames']} frames after: worst "
          f"turn {STATE['worst']:.2e} rad")
