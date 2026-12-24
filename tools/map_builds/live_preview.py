"""Live preview of Claude's headless map builds. Run again to stop.

Claude builds maps in a separate headless Blender. After each build iteration it
writes the map to ~/blender_tests/live/preview.blend (see iteration_log.py). This
script watches that file and links it into the open scene, reloading it in place
whenever it changes, so your view and drone stay put while the design evolves.

- A label at the bottom of the viewport shows the project, iteration and what changed.
- Each new iteration is screenshotted (the largest 3D viewport, as you see it) into
  ~/blender_tests/<project>/viewport/, for a timelapse from your own angle.
- Running the script again stops watching and removes the preview from this scene,
  so a saved file never keeps a link to the test file.

Run it in eternal_return.blend (don't save) or a new file. It refuses to run in
the other synced maps, so a preview link can't end up in one of them.
"""

import bpy
import blf
import glob
import json
import os

LIVE_DIR = os.path.expanduser("~/blender_tests/live")
PREVIEW_PATH = os.path.join(LIVE_DIR, "preview.blend")
PREVIEW_INFO_PATH = os.path.join(LIVE_DIR, "preview.json")
PREVIEW_COLLECTION = "LivePreview"  # must match iteration_log.PREVIEW_COLLECTION
# The user's cloud-synced maps, wherever Proton Drive's folder is
SYNCED_FOLDERS = tuple(glob.glob(os.path.expanduser("~/Library/CloudStorage/ProtonDrive-*-folder/blender/")))
ALLOWED_SYNCED_FILE = "eternal_return.blend"
POLL_SECONDS = 0.5
# Give the viewport time to redraw the new geometry before screenshotting it.
CAPTURE_DELAY = 1.5
# Each "Run Script" executes this file fresh, so state that must survive between the
# start run and the stop run lives in driver_namespace, which lasts the whole session.
STATE_KEY = "_claude_live_preview"


def popup(title, lines, icon='INFO'):
    def draw(self, context):
        for line in lines:
            self.layout.label(text=line)
    # popup_menu segfaults without a window instead of raising, so headless runs only print.
    if not bpy.app.background:
        bpy.context.window_manager.popup_menu(draw, title=title, icon=icon)
    print(title, *lines, sep="\n  ")


def preview_library():
    for lib in bpy.data.libraries:
        if os.path.normpath(bpy.path.abspath(lib.filepath)) == PREVIEW_PATH:
            return lib
    return None


def preview_collection(lib):
    for coll in bpy.data.collections:
        if coll.library == lib and coll.name == PREVIEW_COLLECTION:
            return coll
    return None


def redraw_viewports():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def largest_viewport():
    best = None
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'VIEW_3D' and (best is None or area.width * area.height > best[1].width * best[1].height):
                best = (window, area)
    return best


def draw_label():
    state = bpy.app.driver_namespace.get(STATE_KEY)
    if not state:
        return
    info, error = state["info"], state["error"]
    if error:
        text, color = f"Live preview error: {error}", (1.0, 0.35, 0.3, 1.0)
    elif info:
        text = f"Live  ·  {info['project']}  ·  iteration {info['iteration']}  ·  {info['note']}"
        color = (1.0, 1.0, 1.0, 1.0)
    else:
        text, color = "Live preview: waiting for Claude's first build…", (1.0, 1.0, 1.0, 0.8)
    scale = bpy.context.preferences.system.ui_scale
    blf.size(0, 15 * scale)
    blf.color(0, *color)
    blf.enable(0, blf.SHADOW)
    blf.shadow(0, 3, 0.0, 0.0, 0.0, 0.9)
    blf.position(0, 20 * scale, 20 * scale, 0)
    blf.draw(0, text)
    blf.disable(0, blf.SHADOW)


def capture():
    """Screenshot the largest viewport into the project's viewport/ folder."""
    state = bpy.app.driver_namespace.get(STATE_KEY)
    target = largest_viewport()
    if not state or not state["info"] or not target:
        return None
    info = state["info"]
    out_dir = os.path.expanduser(os.path.join("~/blender_tests", info["project"], "viewport"))
    os.makedirs(out_dir, exist_ok=True)
    window, area = target
    with bpy.context.temp_override(window=window, screen=window.screen, area=area):
        bpy.ops.screen.screenshot_area(filepath=os.path.join(out_dir, f"{info['iteration']:03d}.png"),
                                       check_existing=False)
    return None  # one-shot timer


def load_or_reload():
    """Link the preview the first time; after that, reload the library in place."""
    lib = preview_library()
    if lib:
        lib.reload()
    else:
        with bpy.data.libraries.load(PREVIEW_PATH, link=True) as (src, dst):
            dst.collections = [PREVIEW_COLLECTION]
        lib = preview_library()
    coll = preview_collection(lib)
    if coll is None:
        raise RuntimeError(f"{PREVIEW_PATH} has no '{PREVIEW_COLLECTION}' collection")
    scene_children = bpy.context.scene.collection.children
    if coll not in scene_children.values():
        scene_children.link(coll)


def poll():
    state = bpy.app.driver_namespace.get(STATE_KEY)
    if not state:
        return None
    try:
        mtime = os.stat(PREVIEW_PATH).st_mtime
    except FileNotFoundError:
        return POLL_SECONDS
    if mtime == state["mtime"]:
        return POLL_SECONDS
    state["mtime"] = mtime
    try:
        with open(PREVIEW_INFO_PATH) as f:
            state["info"] = json.load(f)
        load_or_reload()
        state["error"] = None
        bpy.app.timers.register(capture, first_interval=CAPTURE_DELAY)
    except Exception as e:
        state["error"] = str(e)
        print("Live preview:", e)
    redraw_viewports()
    return POLL_SECONDS


def stop(state):
    if bpy.app.timers.is_registered(state["poll"]):
        bpy.app.timers.unregister(state["poll"])
    bpy.types.SpaceView3D.draw_handler_remove(state["draw_handle"], 'WINDOW')
    lib = preview_library()
    if lib:
        bpy.data.libraries.remove(lib)  # also removes the linked collection and objects
    del bpy.app.driver_namespace[STATE_KEY]
    redraw_viewports()


def start():
    state = {"mtime": None, "info": None, "error": None, "poll": poll,
             "draw_handle": bpy.types.SpaceView3D.draw_handler_add(draw_label, (), 'WINDOW', 'POST_PIXEL')}
    bpy.app.driver_namespace[STATE_KEY] = state
    bpy.app.timers.register(poll, first_interval=0.0)


def main():
    path = bpy.data.filepath
    if path.startswith(SYNCED_FOLDERS) and os.path.basename(path) != ALLOWED_SYNCED_FILE:
        popup("Live preview not started", [
            f"{os.path.basename(path)} is a synced map.",
            f"Open {ALLOWED_SYNCED_FILE} (and don't save it) or a new file, then run this again."],
            icon='ERROR')
        return
    if bpy.context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')

    state = bpy.app.driver_namespace.get(STATE_KEY)
    # After opening another file the old timer is gone but the state remains; a run
    # then means "start", after clearing the stale draw handler.
    if state and not bpy.app.timers.is_registered(state["poll"]):
        bpy.types.SpaceView3D.draw_handler_remove(state["draw_handle"], 'WINDOW')
        del bpy.app.driver_namespace[STATE_KEY]
        state = None
    if state:
        stop(state)
        popup("Live preview stopped", ["Watcher off; the preview collection was removed."])
    else:
        start()
        popup("Live preview on", [
            "Watching ~/blender_tests/live/preview.blend.",
            "Each build Claude finishes appears here as the 'LivePreview' collection.",
            "Screenshots go to ~/blender_tests/<project>/viewport/.",
            "Run this script again to stop."])


main()
