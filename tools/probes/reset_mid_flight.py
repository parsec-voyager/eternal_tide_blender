"""Flight harness probe (tools/flight_sim.py --probe): Reset Scale or Reset Locations pressed mid-flight (the panel's
operators, flight.ER_OT_ResetScale / ER_OT_ResetLocations, run as the button runs them), for Fly by the Core
(core_flight.py) against the add-on's own flight: both must keep what the reset did. Flown by the core, the core's
next frame put its own drone back on the rig, undoing it (its scale, or its place in the world the reset moved).

Before the flight, the world is moved off its first coordinates (flight.move_world_origin(), as Keep Drone at Origin
moves it), so Reset Locations has something to move back. The scene is evaluated after that move and after the reset,
as Blender has by the add-on's next tick: without it the add-on's own flight took the drone's places from before each
move, and the two flights stood the move (6.2) apart, a drift that was the probe's alone. RESET (scale or locations, default locations) and RESET_AT
(seconds, default 0.8) from the environment. Each frame (after its evaluation), the drawn camera's place from the
Target object (world units) and the Drone's scale; prints a RESET summary line: both just before the reset, the frame
after it and at the end, and the world offset after.
"""
import os

import bpy

RESET = os.environ.get("RESET", "locations")
RESET_AT = float(os.environ.get("RESET_AT", "0.8"))
STATE = {"done": False, "before": None, "after": None, "end": None}


def setup(m):
    m.move_world_origin(bpy.context.scene, (5.0, -3.0, 2.0))
    bpy.context.view_layer.update()


def measure(m):
    target = bpy.data.objects["Target"].matrix_world.translation
    place = m.drone_camera.matrix_world.translation - target
    return tuple(round(x, 4) for x in place), round(max(m.drone_obj.matrix_world.to_scale()), 6)


def frame(t, frame_count, m, scene):
    now = measure(m)
    if STATE["done"] and STATE["after"] is None:
        STATE["after"] = now
    STATE["end"] = now
    if not STATE["done"] and t >= RESET_AT:
        STATE["before"] = now
        operator = m.ER_OT_ResetLocations if RESET == "locations" else m.ER_OT_ResetScale

        class Button(m.FlightFeatures):
            def report(self, *args):
                pass

        operator.execute(Button(), bpy.context)
        bpy.context.view_layer.update()
        STATE["done"] = True


def report(out):
    offset = tuple(round(x, 4) for x in bpy.context.scene.drone_rig.world_offset)
    print(f"RESET {RESET} at {RESET_AT:g} s: camera from Target, Drone scale: before {STATE['before']}, the frame "
          f"after {STATE['after']}, end {STATE['end']}; world offset after {offset}")
