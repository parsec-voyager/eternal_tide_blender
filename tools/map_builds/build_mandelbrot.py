"""Build the Mandelbrot floor test map for the Zero Gravity Drone add-on, from eternal_return.blend.

Usage:
    Blender -b eternal_return.blend --python build_mandelbrot.py -- <output.blend> [--exact] [--overwrite-map-changes]

--exact builds the floor for the add-on's mandelbrot.py instead of the prototype script: the mapping kept exactly
(mandelbrot_c, mandelbrot_anchor, mandelbrot_scale, written by that module from the repo), the scene's
"mandelbrot_object" naming the floor's object, and the plane shown as its bounds from the start (the add-on draws the
floor and selects the plane on a click that hits nothing). No prototype script.

A flat floor painted with the Mandelbrot set, drawn per pixel on the GPU by mandelbrot_floor.py,
which the map holds as a text (external, so a fixed script on disk reloads): run it in the Text Editor to start
drawing. The floor is a prototype: no add-on changes, and the zoom ends around 1e-13 of the set's width (the float64
reference orbit's limit).

The map's object, Mandelbrot, is a plane at the origin, 200 km across: what you click, and what auto scale measures to
in mesh mode, so loops happen about the point under the drone and the drone never drifts off it. Its custom
properties hold the floor's mapping, c = center + units_per_meter * (p - anchor), which the floor script scales with
every loop, and its look (see the script).

The drone starts 9 m above Seahorse Valley, between the main cardioid and the period-2 bulb, looking along +X (the
real axis, toward the cardioid), with the whole set stretching away to the horizon.
"""
import bpy
import os
import sys

from mathutils import Vector

ARGS = sys.argv[sys.argv.index("--") + 1:]
OUTPUT_PATH = os.path.abspath(ARGS[0])
OUTPUT_DIR = os.path.dirname(OUTPUT_PATH)
MAP_NAME = os.path.splitext(os.path.basename(OUTPUT_PATH))[0]
EXACT = "--exact" in ARGS
HERE = os.path.dirname(os.path.realpath(__file__))     # tools/map_builds, through a link to this script too
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(REPO, "tools")]
FLOOR_SCRIPT = os.path.join(HERE, "mandelbrot_floor.py")

NAME = "Mandelbrot"
PLANE_HALF = 100000.0
# Under the map's origin: the Seahorse Valley point of Wikipedia's Mandelbrot zoom sequence, on the set's edge, with
# detail at every depth
START_C = (-0.743643887037151, 0.131825904205330)
# 10 km per unit of the complex plane: the set is about 30 km across, so the drone at 9 m sees spirals at its feet and
# the whole set to the horizon (the 50 km clip end)
UNITS_PER_METER = 1.0e-4
START_HEIGHT = 9.0
LOOK_AHEAD = 40.0
CLIP_START, CLIP_END = 0.5, 50000.0
LOOP_FACTOR = 2.0
LOOP_MARGIN = 0.98


def json_number(value):
    value = float(value)
    return f"{value:.6f}" if 0 < abs(value) < 0.001 else repr(value)


def config_json(loop=False, loop_factor=10.0, auto_scale=False, auto_scale_mesh=False, min_scale=0.000001,
                max_scale=33000000.0):
    """A full scaling config, laid out like eternal_return/default_config.json, with wrap off and auto scale on all
    three axes"""
    b = lambda value: "true" if value else "false"
    return f"""{{
    "loop": {b(loop)},
    "loop_factor": {json_number(loop_factor)},

    "wrap": false,
    "wrap_config": {{
        "wrap_split_axes": false,
        "wrap_range": [-10.0, 10.0],

        "wrap_split_axes_x": true,
        "wrap_range_x": [-10.0, 10.0],

        "wrap_split_axes_y": true,
        "wrap_range_y": [-10.0, 10.0],

        "wrap_split_axes_z": true,
        "wrap_range_z": [-10.0, 10.0],

        "wrap_rotation": [0.0, 0.0, 0.0],
        "wrap_pivot": null
    }},

    "auto_scale": {b(auto_scale)},
    "auto_scale_config": {{
        "auto_scale_mesh": {b(auto_scale_mesh)},
        "auto_scale_split_axes": false,

        "auto_scale_x": true,
        "auto_scale_y": true,
        "auto_scale_z": true,

        "auto_scale_rotation": [0.0, 0.0, 0.0]
    }},

    "min_scale": {json_number(min_scale)},
    "max_scale": {json_number(max_scale)}
}}
"""


CONFIG_NAME = "mandelbrot_config"
CONFIGS = {
    # Text name: (file name, config)
    # Free flight, no loops: releasing the click mustn't loop about some other point, which the floor would follow
    # but auto scale's plane wouldn't
    "default_config": (f"default_config_{MAP_NAME}", config_json()),
    # Auto scale by the distance to the plane (mesh mode: the point right below), and loop by 2 whenever the drone
    # leaves the 1/2 to 1 band. Loops happen about the point below, so the drone stays over the plane.
    CONFIG_NAME: (CONFIG_NAME, config_json(loop=True, loop_factor=LOOP_FACTOR, auto_scale=True, auto_scale_mesh=True,
                                           min_scale=LOOP_MARGIN / LOOP_FACTOR, max_scale=1.0)),
}


def write_configs():
    texts = {}
    for name, (file_name, content) in CONFIGS.items():
        with open(os.path.join(OUTPUT_DIR, file_name), "w") as f:
            f.write(content)
        text = bpy.data.texts.get(name) or bpy.data.texts.new(name)
        text.clear()
        text.write(content)
        texts[name] = text
    return texts


def build_floor(config_text):
    mesh = bpy.data.meshes.new(NAME)
    h = PLANE_HALF
    mesh.from_pydata([(-h, -h, 0.0), (h, -h, 0.0), (h, h, 0.0), (-h, h, 0.0)], [], [(0, 1, 2, 3)])
    obj = bpy.data.objects.new(NAME, mesh)
    bpy.context.scene.collection.objects.link(obj)
    # Dark, for where the floor script isn't drawing
    obj.color = (0.02, 0.02, 0.03, 1.0)
    obj["scaling_config"] = config_text
    if EXACT:
        # The mapping as the repo's add-on module writes it, loaded as part of its package, for the modules it imports
        sys.path.insert(0, REPO)
        import importlib
        module = importlib.import_module("eternal_return.mandelbrot")
        module.Mapping.write_new(obj, complex(*START_C), UNITS_PER_METER)
        bpy.context.scene[module.SCENE_KEY] = obj.name
        obj.display_type = 'BOUNDS'
        for name, value in module.DEFAULTS.items():
            obj[name] = value
        return obj
    obj["mandelbrot_center"] = START_C
    obj["mandelbrot_anchor"] = (0.0, 0.0)
    obj["mandelbrot_units_per_meter"] = UNITS_PER_METER
    obj["iterations"] = 200
    obj["iterations_per_decade"] = 250
    obj["color_density"] = 0.03
    obj["color_speed"] = 0.0
    obj["resolution"] = 0.5
    obj["show_info"] = True
    return obj


def aim_drone(location, target, scale=1.0):
    """Put the Drone so Drone_Camera is at location, looking at target with world Z up, at scale"""
    drone = bpy.data.objects["Drone"]
    camera = bpy.data.objects["Drone_Camera"]
    camera_in_drone = (camera.matrix_parent_inverse @ camera.matrix_basis).to_3x3().normalized()
    rotation = (Vector(target) - Vector(location)).to_track_quat('-Z', 'Y').to_matrix()
    drone.rotation_euler = (rotation @ camera_in_drone.inverted()).to_euler('XYZ')
    drone.scale = (scale, scale, scale)
    camera.data.clip_start, camera.data.clip_end = CLIP_START * scale, CLIP_END * scale
    bpy.context.view_layer.update()
    drone.location += Vector(location) - camera.matrix_world.translation
    bpy.context.view_layer.update()
    return camera


def floor_script_text():
    """The floor script as an external text, opened in the Scripting workspace's Text Editor. Loaded from the file,
    not written into a new text with its path set afterward: that one stayed internal (is_in_memory), with Text >
    Reload and Resolve Conflict greyed out."""
    old = bpy.data.texts.get("mandelbrot_floor.py")
    if old:
        bpy.data.texts.remove(old)
    text = bpy.data.texts.load(FLOOR_SCRIPT, internal=False)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == 'TEXT_EDITOR':
                area.spaces[0].text = text
    return text


def main():
    scene = bpy.context.scene
    import fog_look
    import user_settings
    kept = user_settings.user_changes(OUTPUT_PATH, allow_map_changes="--overwrite-map-changes" in ARGS)

    for name in ("TwistedTorus.002",):
        if name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[name])
    for name in ("loop_config", "plane_config", "floor_config"):
        if name in bpy.data.texts:
            bpy.data.texts.remove(bpy.data.texts[name])

    texts = write_configs()
    floor = build_floor(texts[CONFIG_NAME])
    fog_look.ensure_fog_look(scene, [floor], earth=True)
    if not EXACT:
        floor_script_text()
    for text in bpy.data.texts:
        if text.filepath.startswith("//"):
            text.filepath = bpy.path.abspath(text.filepath)

    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                area.spaces[0].overlay.show_outline_selected = False
    # The sky with its sun in both modes, after the fog, whose sky light it takes over
    import sky
    if sky.sun_object(scene):
        print(sky.apply(scene))
    scene.control_settings.default_clip_start = CLIP_START
    aim_drone((0.0, 0.0, START_HEIGHT), (LOOK_AHEAD, 0.0, 0.0))

    for line in user_settings.apply_settings(kept):
        print("KEPT the user's", line)
    bpy.context.view_layer.update()
    bpy.ops.wm.save_as_mainfile(filepath=OUTPUT_PATH)
    for name, text in texts.items():
        text.filepath = "//" + CONFIGS[name][0]
    bpy.ops.wm.save_mainfile()
    user_settings.record_build(OUTPUT_PATH)
    print("SAVED", OUTPUT_PATH)


main()
