"""Flight harness probe (tools/flight_sim.py --probe): the features scene's Target flown at the drone and past it, 90
units in a second, for stop at surface where the surface does the moving (auto scale's Mesh setting): its near face goes
over the drone unless the flight is carried along with it."""
import bpy


def setup(m):
    scene = bpy.context.scene
    target = scene.objects["Target"]
    fps = scene.render.fps / scene.render.fps_base
    for seconds, y in ((0.0, 60.0), (0.5, 60.0), (1.5, -30.0)):
        target.location.y = y
        target.keyframe_insert(data_path="location", frame=scene.frame_current + round(seconds * fps))
    for fcurve in target.animation_data.action.layers[0].strips[0].channelbags[0].fcurves:
        for point in fcurve.keyframe_points:
            point.interpolation = 'LINEAR'
    scene.frame_set(scene.frame_current)
    bpy.context.view_layer.update()
