"""An Earth map (a sphere map with 3D tiles: sphere.py's "tiles" setting) exported for a host without Python (the Rust
engine's Godot host, its crates/earth): no geometry at all, since the host streams the tiles itself, only where the
drone starts in the tiles' own coordinates (ECEF meters: the map's axes are the Earth's), the tiles' source and
settings (their screen-space error, the lowest valley level, the valley's reach, the floor, whether the view's motion
counts), the Earth's air (the fog's color, how far you see at sea level, the haze's scale height) and the scene's
flight (tools/export_common.py), in meters: a host in float64 flies the Earth at its true size, so a drone meter is
the drone's size on the map times the meters a map unit is.
    Blender -b <earth.blend> --python tools/export_earth.py -- <folder> [<name>] [--look lat,lon,height]
Writes <name>.earth.json in the folder (the name: the file's, by default). --look: the drone starts over that latitude
and longitude (degrees) at that height over the ellipsoid (meters), looking north and a little down, in place of where
the scene's camera is.
"""

import json
import math
import os
import sys

import bpy
import mathutils

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_common  # noqa: E402


def ecef(lat, lon, height):
    """A latitude, longitude (radians) and height over WGS84's ellipsoid (meters) as Earth-centered meters"""
    flattening = 1.0 / 298.257223563
    e2 = flattening * (2.0 - flattening)
    n = 6378137.0 / math.sqrt(1.0 - e2 * math.sin(lat) ** 2)
    out = (n + height) * math.cos(lat)
    return [out * math.cos(lon), out * math.sin(lon), (n * (1.0 - e2) + height) * math.sin(lat)]


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    look = None
    if "--look" in argv:
        k = argv.index("--look")
        look = [float(x) for x in argv[k + 1].split(",")]
        del argv[k:k + 2]
    folder = os.path.expanduser(argv[0])
    name = argv[1] if len(argv) > 1 else os.path.splitext(os.path.basename(bpy.data.filepath))[0]
    sphere = export_common.addon("sphere")
    tiles3d = export_common.addon("tiles3d")
    scene = bpy.context.scene
    maps = [o for o in sphere.sphere_objects(scene) if sphere.setting(o, "tiles")]
    if not maps:
        raise SystemExit("EXPORT: no sphere map with 3D tiles in this scene")
    obj = maps[0]
    # The map selected (it's what's flown): its scaling config applied first, as the add-on does on a click
    export_common.apply_scaling_config(obj)
    world = sphere.world_of(obj)
    meters = 2.0 ** sphere.meters_log2(obj)
    rig = export_common.rig(obj.matrix_world)
    camera_obj = scene.drone_rig.camera or bpy.data.objects.get("Drone_Camera")
    origin = sphere.origin_meters(world, sphere.lift_of(obj))
    camera = origin + sphere.map_point(obj, camera_obj.matrix_world.translation) / sphere.map_scale(world)
    # The map's sphere is the Earth's sea level at its mean radius: the same latitude, longitude and height on the
    # ellipsoid, where the tiles are (the add-on warps them the other way)
    r = float((camera @ camera) ** 0.5)
    lat, lon, height = math.asin(camera[2] / r), math.atan2(camera[1], camera[0]), r - tiles3d.RADIUS
    if look is not None:
        lat, lon, height = math.radians(look[0]), math.radians(look[1]), look[2]
        # Looking north, 30 degrees under the horizon: -Z the view, Y its up (east, north, up at the place)
        east = mathutils.Vector((-math.sin(lon), math.cos(lon), 0.0))
        north = mathutils.Vector((-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)))
        up = mathutils.Vector((math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)))
        view = math.cos(math.radians(30.0)) * north - math.sin(math.radians(30.0)) * up
        above = math.sin(math.radians(30.0)) * north + math.cos(math.radians(30.0)) * up
        rotation = mathutils.Matrix((east, above, -view)).transposed()
        rig["camera_rotation"] = list(rotation.to_quaternion())
    start = ecef(lat, lon, height)
    rig["drone_scale"] = float(rig["drone_scale"]) * meters
    settings = export_common.scene_settings()
    # The host's units are meters
    settings["unit_scale"] = 1.0
    source = str(sphere.setting(obj, "tiles"))
    data = {
        "kind": "earth",
        "format": 1,
        "name": name,
        # "google", or a tileset's URL (a path only loads where it's there)
        "tiles": source,
        "camera": start,
        "earth": {"error": float(sphere.setting(obj, "tiles_error")), "base": float(sphere.setting(obj, "tiles_base")),
                  "valley": float(sphere.setting(obj, "tiles_valley")), "floor": float(sphere.setting(obj, "tiles_floor")),
                  "motion": bool(sphere.setting(obj, "tiles_motion"))},
        "air": {"color": [float(c) for c in tuple(scene.get("fog_color", (0.114, 0.352, 0.913)))[:3]],
                "distance": float(scene.get("fog_distance", 23000.0)),
                "haze_height": float(scene.get("fog_height", sphere.HAZE_HEIGHT)),
                "clear": [float(c) for c in sphere.CLEAR_AIR], "clear_height": float(sphere.CLEAR_AIR_HEIGHT),
                "extinction": [float(e) for e in tiles3d.EXTINCTION]},
        "config": export_common.config_json(obj.get("scaling_config")),
        "configs": export_common.configs(obj.matrix_world),
        "scene": settings,
        "rig": rig,
    }
    out = os.path.join(folder, f"{name}.earth.json")
    with open(out, "w") as f:
        json.dump(data, f)
    print(f"EXPORT {name}: tiles {source}, over {math.degrees(lat):.4f}, {math.degrees(lon):.4f} at {height:.0f} m, "
          f"drone {rig['drone_scale']:.3g} m, {os.path.getsize(out)} bytes")


main()
