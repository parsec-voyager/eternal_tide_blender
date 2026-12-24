"""What tools/export_map.py and tools/export_scene.py write alike: the scene's settings groups (by the add-on's own
names, with the selected object's scaling config applied first, as the add-on applies it when the drone clicks the
object), its drone rig, its scaling configs and its sky. A host derives its flight from the settings (Godot's
map.rs flight_of())."""

import importlib
import json
import math
import os
import sys
import types

import bpy
import mathutils

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = "eternal_return"


def addon(name):
    """One of the add-on's modules, this repo's copy: the package registered bare first (once), so its modules import
    without the add-on being registered (tools/export_map.py does the same)"""
    if PACKAGE not in sys.modules:
        package = types.ModuleType(PACKAGE)
        package.__path__ = [os.path.join(REPO, PACKAGE)]
        sys.modules[PACKAGE] = package
    return importlib.import_module(f"{PACKAGE}.{name}")


def start_camera():
    """The camera an exported flight starts from: the drone's, as in the add-on; in a file with no drone, the scene's (a
    new file's scene has a camera of its own besides the drone's); None with neither"""
    scene = bpy.context.scene
    return scene.drone_rig.camera or bpy.data.objects.get("Drone_Camera") or scene.camera


def apply_scaling_config(obj):
    """The object's scaling config (its "scaling_config") applied to the scene's settings as the add-on applies it on a
    click (FlightFeatures.set_scaling_config(): the keys it has, degrees and all), in memory only: the exporters never
    save the file. Problems are printed."""
    config = obj.get("scaling_config") if obj is not None else None
    if config is None:
        return

    class Printer:
        """set_scaling_config()'s operator: it only reports"""

        def report(self, _levels, message):
            print(f"EXPORT {message}")

    addon("flight").FlightFeatures.set_scaling_config(Printer(), config, obj.name)


def config_json(value):
    """A scaling config (a Text of JSON, or JSON) as the dict it holds, None if there's none or it isn't one (the
    add-on reports and skips those)"""
    if value is None:
        return None
    flight = addon("flight")
    try:
        found = json.loads(flight.scaling_config_text(value) if isinstance(value, bpy.types.Text) else str(value))
    except (TypeError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def configs(frame):
    """What a host needs to apply scaling configs in flight as the add-on does: the scene's default_config (applied
    when the drone lets go), how configs' own places and turns go into the frame (its inverse matrix, row by row, and
    its rotation), and Keep Drone at Origin's offset (configs' pivots are in the scene's first coordinates)"""
    rotation = frame.to_3x3().normalized().to_quaternion()
    return {"default": config_json(bpy.data.texts.get("default_config")),
            "frame_inverse": [list(row) for row in frame.inverted()], "frame_rotation": list(rotation),
            "world_offset": list(bpy.context.scene.drone_rig.world_offset)}


def sky(frame):
    """The scene's sky as the add-on draws it (solid_sky.py, tools/sky.py's default), and its fog: the fog color
    everywhere (linear), with the Solid sky the sun's disc and glow over it: its direction (the sun lamp's compass
    direction, solid_sky.SUN_HEIGHT degrees up, in the frame's axes), color, the cosines of the angle where its disc is
    whole and where it starts, its brightness over the sky, and its glow's (strength, width) terms. None for a scene
    with no fog color (the Earth's maps, an object scene)."""
    scene = bpy.context.scene
    if "fog_color" not in scene:
        return None
    solid_sky = addon("solid_sky")
    out = {"color": [float(c) for c in tuple(scene["fog_color"])[:3]], "sun": None, "fog": None}
    # The Rendered viewport's fog (tools/fog_look.py: a surface's light fades per channel, the sky's builds up), as
    # the add-on's solid_sky.fog_look() reads it: the distance at scale 1 and each channel's extinction and airlight
    # distances in fog distances; none for a map without it
    look = solid_sky.fog_look(scene) if "fog_distance" in scene else None
    if look is not None:
        extinction, airlight = look
        out["fog"] = {"distance": float(scene["fog_distance"]), "extinction": [float(e) for e in extinction],
                      "airlight": [float(a) for a in airlight]}
    sun = solid_sky.sun_object(scene)
    if sun is not None and bpy.data.collections.get(solid_sky.COLLECTION) is not None:
        toward = sun.matrix_world.to_3x3().col[2]
        azimuth, height = math.atan2(toward.y, toward.x), math.radians(solid_sky.SUN_HEIGHT)
        direction = mathutils.Vector((math.cos(height) * math.cos(azimuth), math.cos(height) * math.sin(azimuth),
                                      math.sin(height)))
        direction = frame.to_3x3().normalized().transposed() @ direction
        radius, edge = math.radians(solid_sky.SUN_RADIUS), math.radians(solid_sky.SUN_EDGE)
        out["sun"] = {"direction": list(direction.normalized()), "color": [float(c) for c in sun.data.color],
                      "whole": math.cos(radius - edge), "starts": math.cos(radius + edge),
                      "brightness": float(solid_sky.SUN_BRIGHTNESS), "glow": [list(g) for g in solid_sky.GLOW],
                      # (how much it lights the surfaces: the Rendered look's sun term, tools/fog_look.py)
                      "light": float(scene.get("sun_light", 0.5))}
    return out


# The scene's settings groups, its settings as a host flies by them and its drone rig: the add-on's own
# (flight_settings.py), which Fly by the Core makes the core's flight from too
_flight_settings = addon("flight_settings")
SETTINGS_GROUPS = _flight_settings.SETTINGS_GROUPS
scene_settings = _flight_settings.scene_settings
rig = _flight_settings.rig
