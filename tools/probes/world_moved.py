"""Flight harness probe (tools/flight_sim.py --probe): the world moved off its first coordinates before the flight
(flight.move_world_origin(), as Keep Drone at Origin moves it: by 5, -3, 2) and the scene evaluated, as Blender has by
the time it draws again: the flight must be the same from there."""
import bpy


def setup(m):
    m.move_world_origin(bpy.context.scene, (5.0, -3.0, 2.0))
    bpy.context.view_layer.update()
