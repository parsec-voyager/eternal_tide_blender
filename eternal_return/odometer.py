"""The meters of the world the drone flies through, for the HUD's readouts (readouts.py): how big it really is, and with
that how far and how fast it really flies, which the core measures (core_flight.CoreDrone.readings()).

Much of what moves the drone in Blender's coordinates doesn't move it in the world it flies through. A wrap or an
endless map's recenter moves it back by a whole range, a step or a lattice vector, to the same place in the world
again. Keep Drone at Origin moves the whole scene under it, the drone with it. A loop scales the drone up or down by the
loop factor, about the point the world repeats around, to the same view at a scale of the world's that many times
finer or coarser. Measured in Blender's coordinates and by the drone's Blender scale, each of these would show as a
burst of speed (a wrap of 1458 m in a frame is 315,000 km/h), and the scale would start over at every loop. These are
jumps, not flight: the core leaves them out of Speed and Scale Speed alike.

A loop in a self-similar world (flight.loops_go_deeper(): endless, substitution, sphere, surface and Mandelbrot maps)
also relabels the world. Its factor's worth of finer world is now the size the coarser one was in Blender's
coordinates, so a Blender unit is the factor's worth fewer meters. A loop about a plain mesh relabels nothing: the
mesh is the same after it, the drone the factor bigger next to it, so the true scale is the Blender scale, and flying
back out reads the drone's normal size again. The meters a Blender unit is are kept as a log2:
the scene's "er_unit_log2", which loops add to and Reset Scale clears, plus the scene's unit scale. A dive of a
thousand loops of 10 is 10^-1000 meters a unit, past any float, and in logs it's exact enough. On the Earth (a sphere
map with a planet or 3D tiles), the map knows its own size instead: its R = rho N map units are the Earth's radius
(sphere.meters_log2()), so it reads the Earth's real meters, from flight to flight, whatever the drone's scale.

Everything else that moves the camera is flight, and counts: the physics, orbit and zoom, a parent's moves, and being
held at a surface or gliding along the 3D tiles' floor.
"""
import math

# How often (frames) the readouts are measured and written anew: 10 times a second at 60 fps
PERIOD = 6

UNIT_KEY = "er_unit_log2"


def scene_unit_log2(scene, looped=True):
    """log2 of the meters a Blender unit is in the scene's world, after its loops if looped (see the module's
    docstring): only a self-similar world's loops relabel it (flight.loops_go_deeper())"""
    unit_scale = scene.unit_settings.scale_length
    loops = float(scene.get(UNIT_KEY, 0.0)) if looped else 0.0
    return loops + (math.log2(unit_scale) if unit_scale > 0.0 else 0.0)


def relabel(scene, factor):
    """A loop scaled the drone by factor: a Blender unit is now factor times fewer meters"""
    if factor > 0.0 and factor != 1.0:
        scene[UNIT_KEY] = float(scene.get(UNIT_KEY, 0.0)) - math.log2(factor)


def reset(scene):
    """The world's meters as they were before any loop: Reset Scale's scale 1 is a scale of 1 again"""
    if UNIT_KEY in scene:
        del scene[UNIT_KEY]
