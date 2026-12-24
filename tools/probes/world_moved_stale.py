"""Flight harness probe (tools/flight_sim.py --probe): as world_moved.py, but the scene not evaluated after the move
(a flight started right after one, before Blender draws again): the Drone object's matrix_world is then still the old
one. The core's flight must not start from it: it took the way between the drone's old place and the camera's new one
for the camera's place on the drone, which grew with the drone's scale (the drawn camera 28 units off the core's pose
after a second of scaling up: core_flight_check.py's "rig against the core's pose")."""
import bpy


def setup(m):
    m.move_world_origin(bpy.context.scene, (5.0, -3.0, 2.0))
