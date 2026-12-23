"""Fixed Inferno views for iteration_log.snapshot(). Each places the drone the way the Inferno's Z auto scale flies it
there (scale proportional to height) with the user's clip (CLIP, times the scale), so the patches that follow
the drone are where they'd be in flight. Kept the same across iterations, so the timelapse frames line up."""
import bpy
from mathutils import Vector

# Drone scale 1 at 9 m up, like clicking in among the 9 m level's arches at scale 1: holding the config, the height
# then stays from 3 to 9 m
HEIGHT_PER_SCALE = 9.0
CLIP = (0.5, 50000.0)
OFFSET = (0.0, 0.0, 0.0)       # added to every view: where a build starts the drone, from the Inferno's center

# Inferno-local camera location and target. The grid is centered on the origin: level 0's lines are at +-4.5 m, level
# 1's at +-1.5 and +-4.5, and so on.
VIEWS = {
    "hall": ((2.0, 0.7, 4.0), (60.0, 4.0, 3.5)),
    "pillar": ((3.2, 3.4, 2.5), (4.5, 4.5, 0.0)),
    "up": ((1.0, 0.3, 3.0), (1.4, 0.6, 30.0)),
    "center": ((0.05, 0.02, 6.0), (20.0, 6.0, 12.0)),
}


NAME = "Inferno"                # the hall's empty


def use_frames():
    """The views for 2d_time_endless (build --frames): 128 m cells, scale 1 at 32 m up, pillars at +-64 m"""
    global NAME, HEIGHT_PER_SCALE, VIEWS
    NAME, HEIGHT_PER_SCALE = "Cubes", 32.0
    VIEWS = {
        "hall": ((14.2, 5.0, 32.0), (600.0, 40.0, 28.0)),
        "pillar": ((40.0, 46.0, 18.0), (64.0, 64.0, 0.0)),
        "up": ((14.0, 4.0, 30.0), (20.0, 9.0, 300.0)),
        "center": ((1.0, 0.5, 60.0), (280.0, 80.0, 120.0)),
    }


def place_drone(local_location, local_target):
    inferno = bpy.data.objects[NAME]
    drone, camera = bpy.data.objects["Drone"], bpy.data.objects["Drone_Camera"]
    location = inferno.matrix_world @ (Vector(local_location) + Vector(OFFSET))
    target = inferno.matrix_world @ (Vector(local_target) + Vector(OFFSET))
    scale = local_location[2] / HEIGHT_PER_SCALE
    camera_in_drone = (camera.matrix_parent_inverse @ camera.matrix_basis).to_3x3().normalized()
    rotation = (target - location).to_track_quat('-Z', 'Y').to_matrix()
    drone.rotation_euler = (rotation @ camera_in_drone.inverted()).to_euler('XYZ')
    drone.scale = (scale, scale, scale)
    camera.data.clip_start, camera.data.clip_end = CLIP[0] * scale, CLIP[1] * scale
    bpy.context.view_layer.update()
    drone.location += location - camera.matrix_world.translation
    bpy.context.view_layer.update()
    return camera


def views():
    return {name: (lambda loc=loc, target=target: place_drone(loc, target)) for name, (loc, target) in VIEWS.items()}
