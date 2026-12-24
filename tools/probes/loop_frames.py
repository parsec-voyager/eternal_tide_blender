"""Flight harness probe (tools/flight_sim.py --probe, with --timing: the harness's own seam pictures settle the maps):
whether a frame in which an endless map moved under the drone (its world looped, or its anchor recentered) is drawn with
the map where the drone is. The add-on makes those moves inside the frame (flight.map_moves()), and what the maps draw,
their floor levels and 3D frames, stands where it stood before until they're settled: the frame shown, a loop's size
off, when only the next tick did it.

Each such frame is rendered as it's drawn, then with the maps settled as a tick does it, and again; from LOOPS_FROM s,
LOOPS_MOST of them at most. Prints a LOOPFRAMES line: how many, the worst change of the view, PASS or FAIL
(over LOOPS_LEFT of the view changed: a build landing in between changes a little; the worst one's two pictures,
drawn and settled, are in <LOOPS_OUT>/loop_frame.png, one above the other)."""
import os
import tempfile

import bpy
import numpy as np

FROM = float(os.environ.get("LOOPS_FROM", "0"))
OUT = os.environ.get("LOOPS_OUT")
MOST = int(os.environ.get("LOOPS_MOST", "12"))
LEFT = float(os.environ.get("LOOPS_LEFT", "0.08"))
CHANGED = 0.12
ROWS = []
SEEN = {}


def rendered(scene, path):
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(path, check_existing=False)
    width, height = image.size
    pixels = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    return pixels.reshape(height, width, 4)[..., :3]


def places(m, flying):
    """Where each endless map's world stands (its anchor, which a loop or recenter moves), by its name"""
    found = {obj.name: str(obj.get(m.anchored_map(obj).STATE)) for obj in flying.sphere_maps()}
    found.update({obj.name: str(list(obj[m.endless.ANCHOR])) for obj in flying.endless_maps()})
    return found


def frame(t, number, m, scene):
    flown = m.core_flight.current
    if flown is None:
        return
    flying = flown.features
    now, before = places(m, flying), dict(SEEN)
    SEEN.clear()
    SEEN.update(now)
    if t < FROM or len(ROWS) >= MOST or not any(before.get(name, place) != place for name, place in now.items()):
        return
    path = os.path.join(OUT or tempfile.gettempdir(), "_loop_frame.png")
    drawn = rendered(scene, path)
    camera = m.get_camera_matrix()
    flying.refresh_fractals(camera.translation, camera)
    flying.settle_parts(camera)
    settled = rendered(scene, path)
    os.remove(path)
    share = float((np.abs(drawn - settled).max(axis=2) > CHANGED).mean())
    if OUT and share > max((row[2] for row in ROWS), default=0.0):
        both = np.ones((2 * drawn.shape[0], drawn.shape[1], 4), dtype=np.float32)
        both[..., :3] = np.concatenate((settled, drawn))        # (an image's first row is its lowest)
        image = bpy.data.images.new("_loop_frame", both.shape[1], both.shape[0])
        image.pixels.foreach_set(both.ravel())
        image.filepath_raw, image.file_format = os.path.join(OUT, "loop_frame.png"), 'PNG'
        image.save()
        bpy.data.images.remove(image)
    ROWS.append((t, number, share))


def report(out):
    if not ROWS:
        print("LOOPFRAMES none: no map looped or recentered", flush=True)
        return
    t, number, worst = max(ROWS, key=lambda row: row[2])
    print(f"LOOPFRAMES {len(ROWS)} frames with a map's loop or recenter: the view drawn is at most {worst:.1%} off the "
          f"settled one's, at t={t:.2f} (f{number}); {sum(row[2] > LEFT for row in ROWS)} over {LEFT:.0%}: "
          f"{'FAIL' if worst > LEFT else 'PASS'}", flush=True)
