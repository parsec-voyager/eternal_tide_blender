"""The scene's flight settings as a host flies by them: its settings groups by the add-on's own names (scene_settings())
and its drone rig (rig()). What the exporters write for Godot's host (tools/export_common.py, which takes them from
here), and what Fly by the Core (core_flight.py) makes the core's flight from, so both hosts' flights come from the same
numbers."""

import bpy

# The scene's settings groups a host flies by (the add-on's PropertyGroups on the scene): the controls and every
# feature's settings, each control's controller axis, the stick rates, the drone's physics and the HUD's switches
SETTINGS_GROUPS = ("control_settings", "control_axes", "stick_rates", "drone_physics", "drone_hud")


def scene_settings():
    """The scene's settings as they are, each group's properties by their own names (JSON: numbers, true or false,
    text, an enum's identifier, a vector's numbers in a list), and the meters a unit is: what a host derives its flight
    from (Godot's map.rs flight()), edits live and saves, by the same names as Blender's"""
    scene = bpy.context.scene
    out = {}
    for group_name in SETTINGS_GROUPS:
        group = getattr(scene, group_name)
        values = {}
        for prop in group.bl_rna.properties:
            if prop.identifier in ("rna_type", "name") or prop.type in ('POINTER', 'COLLECTION'):
                continue
            value = getattr(group, prop.identifier)
            if prop.type in ('FLOAT', 'INT') and getattr(prop, "array_length", 0):
                value = [float(v) for v in value]
            elif prop.type == 'FLOAT':
                value = float(value)
            elif prop.type == 'INT':
                value = int(value)
            elif prop.type == 'BOOLEAN':
                value = bool(value)
            else:
                value = str(value)
            values[prop.identifier] = value
        out[group_name] = values
    out["unit_scale"] = float(scene.unit_settings.scale_length)
    return out


def rig(frame):
    """The drone rig as it stands (not settings): the drone's scale, its camera's clip planes in drone meters, its lens,
    its rotation in the frame's axes (frame: the map object's matrix, or the world's: the identity) and on the drone
    at rest (quaternions w, x, y, z)"""
    scene = bpy.context.scene
    drone, camera = scene.drone_rig.drone, scene.drone_rig.camera
    rotation = lambda m: m.to_3x3().normalized()
    out = {"drone_scale": max(drone.matrix_world.to_scale()) if drone is not None else 1.0}
    if camera is not None:
        out["clip"] = [float(camera.data.clip_start) / out["drone_scale"], float(camera.data.clip_end) / out["drone_scale"]]
        lens = camera.data
        out["lens"] = {"lens": float(lens.lens), "sensor": float(lens.sensor_width),
                       "sensor_height": float(lens.sensor_height), "fit": str(lens.sensor_fit),
                       "aspect": scene.render.resolution_x / max(scene.render.resolution_y, 1)}
        out["camera_rotation"] = list((rotation(frame).transposed() @ rotation(camera.matrix_world)).to_quaternion())
        if drone is not None:
            out["camera"] = list((rotation(drone.matrix_world).transposed() @ rotation(camera.matrix_world)).to_quaternion())
    return out
