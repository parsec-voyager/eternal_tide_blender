"""Flight harness probe (tools/flight_sim.py --probe): the scene's gravity set to 0 before the flight, so a drone with
no sticks stays exactly at rest (nothing of its pose changes from frame to frame), for the cases a flight at rest
shows alone: a frame whose pose is unchanged isn't written to the rig (core_flight.CoreDrone.write()), and a
Camera Tilt change at rest (tools/probes/tilt_change.py) must turn the camera all the same."""
import bpy


def setup(m):
    bpy.context.scene.drone_physics.gravity = 0.0
