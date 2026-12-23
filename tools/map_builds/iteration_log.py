"""Record each iteration of a headless map build, so the design process can be watched.

Build scripts import this module and call snapshot() once per build iteration:

    import iteration_log          # beside the build scripts, in tools/map_builds
    iteration_log.snapshot("octagon_floor", "thinner pillars so they stop flickering",
                           views={"overview": ((300, -300, 200), (0, 0, 0))})

snapshot() does two things:

1. Live preview. It writes every map collection to ~/blender_tests/live/preview.blend,
   plus preview.json with the project, iteration number and note. live_preview.py,
   running in the user's open Blender, links that file and reloads it whenever it
   changes, so each iteration appears in their viewport without moving their view.
2. Recording. It renders Workbench stills from fixed views into
   ~/blender_tests/<project>/iterations/NNN_<view>.png, with the note stamped on
   each image, and copies the build script to NNN_build.py so any iteration can be
   rebuilt. make_timelapse.py turns the stills into a video.

Renders happen in a temporary scene, so the build's own scene settings (EEVEE,
resolution, camera) are left exactly as the build script set them.
"""

import bpy
import json
import math
import os
import shutil
import sys
import time
from mathutils import Matrix, Vector

LIVE_DIR = os.path.expanduser("~/blender_tests/live")
PREVIEW_PATH = os.path.join(LIVE_DIR, "preview.blend")
PREVIEW_INFO_PATH = os.path.join(LIVE_DIR, "preview.json")
# live_preview.py links this collection by name, so the two must agree.
PREVIEW_COLLECTION = "LivePreview"
# The drone rig lives in the scene collection of every map; it is not map geometry.
RIG_NAMES = {"Drone", "Drone_Camera", "clip_start"}

RENDER_SIZE = (960, 540)


def project_dir(project):
    return os.path.expanduser(os.path.join("~/blender_tests", project))


def _next_iteration(log_path):
    """Iteration numbers continue across runs, so they come from the log, not a counter."""
    if not os.path.exists(log_path):
        return 1
    with open(log_path) as f:
        numbers = [int(line.split("\t", 1)[0]) for line in f if line[:1].isdigit()]
    return max(numbers, default=0) + 1


def _gather_preview_collection(scene):
    """Collect the map into one unlinked collection: every child collection, plus loose
    objects in the scene collection that aren't the drone rig or a test camera."""
    coll = bpy.data.collections.new(PREVIEW_COLLECTION)
    for child in scene.collection.children:
        coll.children.link(child)
    for obj in scene.collection.objects:
        if obj.name not in RIG_NAMES and obj.type != 'CAMERA':
            coll.objects.link(obj)
    return coll


def _publish_live(coll, info):
    """Write the preview atomically: live_preview.py polls the file's mtime, and must
    never see a half-written file."""
    os.makedirs(LIVE_DIR, exist_ok=True)
    tmp_info = PREVIEW_INFO_PATH + ".tmp"
    with open(tmp_info, "w") as f:
        json.dump(info, f)
    os.replace(tmp_info, PREVIEW_INFO_PATH)
    # The .tmp name must still end in .blend, or Blender refuses to write it.
    tmp_blend = os.path.join(LIVE_DIR, "preview.tmp.blend")
    # ABSOLUTE keeps external Text configs and images working from the new location.
    bpy.data.libraries.write(tmp_blend, {coll}, path_remap='ABSOLUTE', fake_user=True)
    os.replace(tmp_blend, PREVIEW_PATH)


def _look_at(location, target, up=(0, 0, 1)):
    forward = (Vector(target) - Vector(location)).normalized()
    if abs(forward.dot(Vector(up))) > 0.999:  # looking straight up or down
        up = (0, 1, 0)
    right = forward.cross(Vector(up)).normalized()
    cam_up = right.cross(forward)
    m = Matrix((right, cam_up, -forward)).transposed().to_4x4()
    m.translation = Vector(location)
    return m


def _default_view(coll, fov):
    """A three-quarter overview that frames every mesh in the preview."""
    corners = [obj.matrix_world @ Vector(c) for obj in coll.all_objects
               if obj.type == 'MESH' for c in obj.bound_box]
    if not corners:
        return _look_at((10, -10, 7), (0, 0, 0)), 100.0
    lo = Vector(min(c[i] for c in corners) for i in range(3))
    hi = Vector(max(c[i] for c in corners) for i in range(3))
    center, radius = (lo + hi) / 2, max((hi - lo).length / 2, 1e-3)
    distance = radius / math.sin(fov / 2)
    location = center + Vector((1, -1, 0.7)).normalized() * distance
    return _look_at(location, center), distance + 2 * radius


def _copy_props(src, dst):
    for prop in src.bl_rna.properties:
        if not prop.is_readonly and prop.identifier != "rna_type":
            try:
                setattr(dst, prop.identifier, getattr(src, prop.identifier))
            except (AttributeError, TypeError, ValueError):
                pass


def _render_views(scene, coll, views, out_prefix, caption):
    """Render each view from a temporary scene, so the build's own scene is untouched."""
    tmp = bpy.data.scenes.new("_IterationRender")
    tmp.collection.children.link(coll)
    # Workbench reads its look from scene.display.shading; inherit the build's choice
    # (e.g. Flat + Attribute colors) and its view transform.
    _copy_props(scene.display.shading, tmp.display.shading)
    tmp.view_settings.view_transform = scene.view_settings.view_transform
    # Without a world the background is undefined (white in some renders, black in others).
    tmp.world = scene.world
    r = tmp.render
    r.engine = 'BLENDER_WORKBENCH'
    r.resolution_x, r.resolution_y = RENDER_SIZE
    r.resolution_percentage = 100
    r.use_stamp = True
    for prop in r.bl_rna.properties.keys():
        if prop.startswith("use_stamp_"):
            setattr(r, prop, False)
    r.use_stamp_note = True
    r.stamp_font_size = 20
    r.stamp_foreground = (1, 1, 1, 1)
    r.stamp_background = (0, 0, 0, 0.75)

    cam_data = bpy.data.cameras.new("_IterationCam")
    cam = bpy.data.objects.new("_IterationCam", cam_data)
    tmp.collection.objects.link(cam)
    tmp.camera = cam
    paths = []
    try:
        for name, view in (views or {"overview": None}).items():
            if callable(view):
                # Maps whose geometry follows the drone (by drivers) need the drone placed for the view, and its
                # camera's lens and clip, so the function does the placing and returns the camera to look through
                source = view()
                bpy.context.view_layer.update()
                m = source.matrix_world
                cam.matrix_world = Matrix.Translation(m.translation) @ m.to_quaternion().to_matrix().to_4x4()
                for attr in ("lens", "sensor_width", "sensor_fit", "clip_start", "clip_end"):
                    setattr(cam_data, attr, getattr(source.data, attr))
            else:
                if view is None:
                    cam.matrix_world, clip_end = _default_view(coll, cam_data.angle)
                elif isinstance(view, Matrix):
                    cam.matrix_world, clip_end = view, 10000.0
                else:
                    cam.matrix_world = _look_at(view[0], view[1])
                    clip_end = view[2] if len(view) > 2 else 10000.0
                cam_data.clip_end = clip_end
                cam_data.clip_start = clip_end * 1e-5
            r.stamp_note_text = f"{caption}   [{name}]"
            r.filepath = f"{out_prefix}_{name}.png"
            bpy.ops.render.render(write_still=True, scene=tmp.name)
            paths.append(r.filepath)
    finally:
        bpy.data.objects.remove(cam)
        bpy.data.cameras.remove(cam_data)
        bpy.data.scenes.remove(tmp)
    return paths


def _build_script_path():
    for flag in ("--python", "-P"):
        if flag in sys.argv:
            i = sys.argv.index(flag)
            if i + 1 < len(sys.argv):
                return sys.argv[i + 1]
    return None


def snapshot(project, note, views=None, live=True, record=True):
    """Publish and record one build iteration.

    project: folder name under ~/blender_tests/ for the recording.
    note:    one line on what changed this iteration. It is stamped on the renders
             and shown in the live viewport label, so write it for the user.
    views:   {name: (location, target[, clip_end]), a camera Matrix, or a function that
             sets the scene up (e.g. places the drone) and returns the camera object to
             render through}. Leave as None for one automatic overview. Keep the same
             views across iterations, so the frames line up in the timelapse.
    """
    scene = bpy.context.scene
    bpy.context.view_layer.update()
    out_dir = os.path.join(project_dir(project), "iterations")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "log.tsv")
    n = _next_iteration(log_path)
    caption = f"{project}  ·  iteration {n}  ·  {note}"

    coll = _gather_preview_collection(scene)
    paths = []
    try:
        if live:
            _publish_live(coll, {"project": project, "iteration": n, "note": note,
                                 "time": time.strftime("%H:%M:%S")})
        if record:
            paths = _render_views(scene, coll, views, os.path.join(out_dir, f"{n:03d}"), caption)
            script = _build_script_path()
            if script and os.path.exists(script):
                shutil.copy(script, os.path.join(out_dir, f"{n:03d}_build.py"))
        with open(log_path, "a") as f:
            f.write(f"{n}\t{time.strftime('%Y-%m-%d %H:%M:%S')}\t{note}\n")
    finally:
        bpy.data.collections.remove(coll)
    print(f"ITERATION {project} #{n}: {note}")
    for p in paths:
        print(f"  {p}")
    return n, paths
